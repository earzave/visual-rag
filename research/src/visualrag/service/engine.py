"""Motor del servicio: ingesta, búsqueda (texto, imagen, región) y reconstrucción desde códigos."""
from __future__ import annotations

import hashlib
import io
from collections.abc import Callable

import imagehash
import numpy as np
from PIL import Image, UnidentifiedImageError

from ..data.ingest import _to_signed64
from ..eval.adaptive import window_pool
from ..index.qdrant_index import GlobalIndex
from ..quantization.codebooks import adapter, code_ks
from .codes_io import pack_codes, packed_size, unpack_codes
from .stores import BlobStore, Catalog, ImageRecord

MAX_BYTES = 20 * 1024 * 1024
MAX_WINDOWS = 1000


class InvalidInput(ValueError):
    pass


class CodecUnavailable(RuntimeError):
    pass


class CodeCodec:
    """Pipeline de códigos: features de parche → codebook → (embedding, ventanas, reconstrucción).

    `reconstruct_fn(features (P, D)) -> PIL.Image`; en producción es el decoder de píxeles de la Fase 4.
    """

    def __init__(self, patch_encoder, model, ridge, reconstruct_fn: Callable | None = None,
                 window: int = 8, stride: int = 4):
        self.penc, self.model, self.ridge, self.reconstruct_fn = patch_encoder, model, ridge, reconstruct_fn
        self.enc, self.dec = adapter(model)
        self.ks = code_ks(model)
        self.grid = tuple(patch_encoder.grid)
        self.n_patches = self.grid[0] * self.grid[1]
        self.window, self.stride = window, stride

    def encode(self, im: Image.Image) -> np.ndarray:
        feats = self.penc.encode_images([im])[0].astype(np.float32)
        return self.enc(feats)

    def decoded(self, codes: np.ndarray) -> np.ndarray:
        return self.dec(codes)

    def embedding(self, codes: np.ndarray) -> np.ndarray:
        return self.ridge.predict(self.decoded(codes).mean(0, keepdims=True))[0]

    def window_vectors(self, codes: np.ndarray) -> np.ndarray:
        w = window_pool(self.decoded(codes)[None], self.grid, self.window, self.stride)[0]
        return self.ridge.predict(w)

    def reconstruct(self, codes: np.ndarray) -> Image.Image:
        if self.reconstruct_fn is None:
            raise CodecUnavailable("no hay decoder de píxeles configurado")
        return self.reconstruct_fn(self.decoded(codes))


class Engine:
    def __init__(self, clip, index: GlobalIndex, blobs: BlobStore, catalog: Catalog,
                 codec: CodeCodec | None = None, region_index: GlobalIndex | None = None):
        self.clip, self.index, self.blobs, self.catalog = clip, index, blobs, catalog
        self.codec, self.region_index = codec, region_index
        self.index.ensure()
        if self.region_index is not None:
            self.region_index.ensure()

    # ---- ingesta -------------------------------------------------------------------------
    @staticmethod
    def _open(data: bytes) -> Image.Image:
        if len(data) > MAX_BYTES:
            raise InvalidInput("archivo demasiado grande")
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
            im = Image.open(io.BytesIO(data))
            im.load()
        except (UnidentifiedImageError, OSError) as e:
            raise InvalidInput(f"imagen inválida: {e}") from e
        return im.convert("RGB")

    def ingest(self, data: bytes, name: str) -> tuple[ImageRecord, bool]:
        im = self._open(data)
        sha = hashlib.sha256(data).hexdigest()
        existing = self.catalog.by_sha(sha)
        if existing:
            return existing, False
        ph = _to_signed64(int(str(imagehash.phash(im, hash_size=8)), 16))
        rec = self.catalog.add(ImageRecord(0, sha, name, im.width, im.height, ph))
        self.blobs.put(f"originals/{sha}", data, "application/octet-stream")
        self._index_image(rec, im)
        return rec, True

    def _index_image(self, rec: ImageRecord, im: Image.Image) -> None:
        vec = self.clip.encode_images([im])
        self.index.upsert([rec.id], vec, [{"image_id": rec.id, "name": rec.name}])
        if self.codec is not None:
            codes = self.codec.encode(im)
            packed = pack_codes(codes, self.codec.ks)
            key = f"codes/{rec.sha256}.bin"
            self.blobs.put(key, packed)
            self.catalog.update_codes(rec.id, key, len(packed))
            rec.codes_key, rec.code_bytes = key, len(packed)
            if self.region_index is not None:
                wv = self.codec.window_vectors(codes)
                if len(wv) > MAX_WINDOWS:
                    raise InvalidInput("demasiadas ventanas por imagen")
                self.region_index.upsert([rec.id * MAX_WINDOWS + j for j in range(len(wv))], wv,
                                         [{"image_id": rec.id, "window": j} for j in range(len(wv))])

    def reindex(self) -> int:
        """Reconstruye los índices re-embebiendo los originales con el encoder actual."""
        self.index.recreate()
        if self.region_index is not None:
            self.region_index.recreate()
        n = 0
        for image_id in self.catalog.all_ids():
            rec = self.catalog.get(image_id)
            im = self._open(self.blobs.get(f"originals/{rec.sha256}"))
            self._index_image(rec, im)
            n += 1
        return n

    # ---- búsqueda ------------------------------------------------------------------------
    def _hits(self, scored) -> list[dict]:
        out = []
        for image_id, score, _ in scored:
            rec = self.catalog.get(image_id)
            if rec:
                out.append({"id": rec.id, "name": rec.name, "score": score, "sha256": rec.sha256})
        return out

    def search_text(self, query: str, k: int) -> list[dict]:
        if not query.strip():
            raise InvalidInput("consulta vacía")
        return self._hits(self.index.search_scored(self.clip.encode_texts([query])[0], k))

    def search_image(self, data: bytes, k: int) -> list[dict]:
        return self._hits(self.index.search_scored(self.clip.encode_images([self._open(data)])[0], k))

    def search_region(self, data: bytes, k: int) -> dict:
        q = self.clip.encode_images([self._open(data)])[0]
        if self.region_index is None:
            return {"mode": "global", "hits": self._hits(self.index.search_scored(q, k))}
        best: dict[int, float] = {}
        for _, score, payload in self.region_index.search_scored(q, k * 20):
            best[payload["image_id"]] = max(best.get(payload["image_id"], -1.0), score)
        ranked = sorted(best.items(), key=lambda t: -t[1])[:k]
        return {"mode": "windows", "hits": self._hits([(i, s, {}) for i, s in ranked])}

    # ---- reconstrucción ------------------------------------------------------------------
    def reconstruct(self, image_id: int) -> tuple[bytes, dict]:
        if self.codec is None:
            raise CodecUnavailable("el servicio no tiene codec de códigos configurado")
        rec = self.catalog.get(image_id)
        if rec is None or not rec.codes_key:
            raise KeyError(image_id)
        codes = unpack_codes(self.blobs.get(rec.codes_key), self.codec.n_patches, self.codec.ks)
        buf = io.BytesIO()
        self.codec.reconstruct(codes).save(buf, format="PNG")
        info = {"code_bytes": rec.code_bytes, "packed_expected": packed_size(self.codec.n_patches, self.codec.ks)}
        return buf.getvalue(), info
