"""Motor de DEMO para humo e integración sin modelos ni GPU.

Los embeddings son miniaturas proyectadas al azar y el texto se hashea por palabra: la búsqueda por
texto NO es semántica. Sirve para probar el flujo completo (ingesta, índice, códigos, reconstrucción,
API) y para tests de integración. No se usa en la medición del proyecto.
"""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

from ..eval.shared_codebook import RidgeMap
from ..index.qdrant_index import GlobalIndex, make_client
from ..quantization.codebooks import VQ
from .engine import CodeCodec, Engine
from .stores import MemoryBlobStore, MemoryCatalog

GRID = (4, 4)


class DemoClip:
    name, dim = "demo-clip", 32

    def __init__(self):
        self.proj = np.random.default_rng(0).normal(size=(64, self.dim)).astype(np.float32)

    @staticmethod
    def _norm(v):
        return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)

    def encode_images(self, images):
        th = [np.asarray(im.convert("L").resize((8, 8), Image.BILINEAR), dtype=np.float32).ravel() / 255.0 - 0.5
              for im in images]
        return self._norm(np.stack(th) @ self.proj)

    def encode_texts(self, texts):
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for w in t.lower().split():
                seed = int(hashlib.sha256(w.encode()).hexdigest()[:8], 16)
                v += np.random.default_rng(seed).normal(size=self.dim)
            out.append(v)
        return self._norm(np.stack(out))


class DemoPatch:
    name, dim, grid = "demo-patch", 3, GRID

    def encode_images(self, images):
        out = []
        for im in images:
            a = np.asarray(im.convert("RGB").resize((GRID[1] * 8, GRID[0] * 8), Image.BILINEAR), dtype=np.float32) / 255.0
            cells = a.reshape(GRID[0], 8, GRID[1], 8, 3).mean(axis=(1, 3))
            out.append(cells.reshape(-1, 3))
        return np.stack(out).astype(np.float16)


def _reconstruct(feats: np.ndarray) -> Image.Image:
    a = (np.clip(feats.reshape(GRID[0], GRID[1], 3), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a).resize((64, 64), Image.NEAREST)


def build_demo_engine(qdrant_url: str | None = ":memory:", with_codec: bool = True) -> Engine:
    clip = DemoClip()
    client = make_client(qdrant_url)
    index = GlobalIndex(client, "global_demo_fp32", clip.dim)
    codec = region = None
    if with_codec:
        rng = np.random.default_rng(1)
        penc = DemoPatch()
        # codebook: colores uniformes en todo el cubo RGB (el ruido promediado se concentra en grises)
        model = VQ(64, seed=0).fit(rng.random((4000, 3)).astype(np.float32))
        # mapa ridge: imágenes de 2x2 bloques de colores aleatorios
        train_imgs = []
        for _ in range(300):
            blocks = rng.integers(0, 255, (2, 2, 3), dtype=np.uint8)
            train_imgs.append(Image.fromarray(blocks).resize((64, 64), Image.NEAREST))
        feats = penc.encode_images(train_imgs).astype(np.float32)
        pooled = np.stack([model.decode(model.encode(f)).mean(0) for f in feats])
        ridge = RidgeMap(1e-3).fit(pooled, clip.encode_images(train_imgs))
        codec = CodeCodec(penc, model, ridge, _reconstruct, window=2, stride=2)
        region = GlobalIndex(client, "patches_demo", clip.dim)
    return Engine(clip, index, MemoryBlobStore(), MemoryCatalog(), codec, region)
