"""Códecs convencionales (JPEG, WebP) vía Pillow: el baseline de referencia de H2."""
from __future__ import annotations

import io
import time
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from ..eval.quality import Lpips, all_metrics


def roundtrip(im: Image.Image, fmt: str, quality: int) -> tuple[int, Image.Image, float, float]:
    """Devuelve (bytes, imagen decodificada, t_encode, t_decode)."""
    buf = io.BytesIO()
    t0 = time.perf_counter()
    im.save(buf, format=fmt.upper(), quality=quality)
    t1 = time.perf_counter()
    size = buf.tell()
    buf.seek(0)
    dec = Image.open(buf).convert("RGB")
    dec.load()
    return size, dec, t1 - t0, time.perf_counter() - t1


def sweep(paths: Sequence[Path], fmt: str, qualities: Sequence[int],
          lpips_fn: Lpips | None = None, resize: int | None = None) -> list[dict]:
    """Curva tasa-calidad promediada sobre `paths` para un formato.

    `resize`: si se indica, las imágenes se reescalan a resize×resize antes de comprimir, para
    comparar con métodos que trabajan a resolución fija (VQ-VAE, decoder de la Fase 4)."""
    rows = []
    for q in qualities:
        acc = {"bytes": [], "bpp": [], "t_enc": [], "t_dec": []}
        met: dict[str, list[float]] = {}
        for p in paths:
            with Image.open(p) as im:
                ref = im.convert("RGB")
            if resize:
                ref = ref.resize((resize, resize), Image.BICUBIC)
            size, dec, te, td = roundtrip(ref, fmt, q)
            acc["bytes"].append(size)
            acc["bpp"].append(8.0 * size / (ref.width * ref.height))
            acc["t_enc"].append(te)
            acc["t_dec"].append(td)
            for k, v in all_metrics(ref, dec, lpips_fn).items():
                met.setdefault(k, []).append(v)
        mean = lambda xs: float(sum(xs) / len(xs))  # noqa: E731
        fam = f"{fmt}_{resize}" if resize else fmt
        rows.append({"method": f"{fam}_q{q}", "family": fam, "param": q,
                     "bytes": mean(acc["bytes"]), "bpp": mean(acc["bpp"]),
                     "t_encode_s": mean(acc["t_enc"]), "t_decode_s": mean(acc["t_dec"]),
                     **{k: mean([x for x in v if x != float("inf")] or [99.0]) for k, v in met.items()},
                     "n_images": len(paths)})
    return rows
