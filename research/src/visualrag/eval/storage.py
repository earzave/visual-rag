"""F1-T5: almacenamiento del baseline (originales, JPEG/WebP recomprimidos, embeddings)."""
from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def _encoded_size(im: Image.Image, fmt: str, quality: int) -> int:
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=quality)
    return buf.tell()


def measure_storage(paths: Sequence[Path], embedding_dim: int,
                    qualities: Sequence[int] = (95, 75, 50), n_sample: int | None = None,
                    seed: int = 0) -> dict:
    paths = list(paths)
    if n_sample and n_sample < len(paths):
        rng = np.random.default_rng(seed)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), n_sample, replace=False))]
    orig, recomp = [], {f"{f}_q{q}": [] for f in ("jpeg", "webp") for q in qualities}
    for p in paths:
        orig.append(p.stat().st_size)
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            for f in ("jpeg", "webp"):
                for q in qualities:
                    recomp[f"{f}_q{q}"].append(_encoded_size(rgb, f.upper(), q))
    mean = lambda xs: float(np.mean(xs))  # noqa: E731
    emb = {"fp32": embedding_dim * 4, "fp16": embedding_dim * 2, "int8": embedding_dim}
    return {
        "n_images_measured": len(paths),
        "bytes_per_image_original_mean": mean(orig),
        "bytes_per_image_recompressed_mean": {k: mean(v) for k, v in recomp.items()},
        "bytes_per_embedding": emb,
        "embedding_fraction_of_original_fp32": emb["fp32"] / mean(orig),
    }
