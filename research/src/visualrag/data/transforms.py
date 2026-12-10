"""Transformaciones deterministas para las consultas imagen→imagen (docs/relevancia.md)."""
from __future__ import annotations

import io

from PIL import Image


def center_crop_80(im: Image.Image) -> Image.Image:
    w, h = im.size
    cw, ch = int(w * 0.8), int(h * 0.8)
    left, top = (w - cw) // 2, (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch))


def resize_half(im: Image.Image) -> Image.Image:
    w, h = im.size
    return im.resize((max(1, w // 2), max(1, h // 2)), Image.BICUBIC)


def jpeg_q50(im: Image.Image) -> Image.Image:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=50)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


TRANSFORMS = {"crop80": center_crop_80, "resize50": resize_half, "jpeg50": jpeg_q50}
