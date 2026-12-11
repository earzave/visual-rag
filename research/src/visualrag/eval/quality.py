"""Métricas de calidad de reconstrucción: PSNR, SSIM y LPIPS (opcional, requiere torch)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def _arr(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.float32)


def psnr(a: Image.Image, b: Image.Image) -> float:
    mse = float(np.mean((_arr(a) - _arr(b)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0**2 / mse)


def ssim(a: Image.Image, b: Image.Image) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(_arr(a), _arr(b), channel_axis=2, data_range=255.0))


class Lpips:
    """LPIPS (AlexNet). Importa torch/lpips de forma perezosa."""

    def __init__(self, net: str = "alex", device: str | None = None):
        import lpips
        import torch
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = lpips.LPIPS(net=net).to(self.device).eval()

    def __call__(self, a: Image.Image, b: Image.Image) -> float:
        t = self._torch

        def prep(im):
            x = t.from_numpy(_arr(im) / 127.5 - 1.0).permute(2, 0, 1)[None]
            return x.to(self.device)

        with t.no_grad():
            return float(self.model(prep(a), prep(b)).item())


def all_metrics(ref: Image.Image, rec: Image.Image, lpips_fn: Lpips | None = None) -> dict[str, float]:
    if ref.size != rec.size:
        rec = rec.resize(ref.size, Image.BICUBIC)
    out = {"psnr": psnr(ref, rec), "ssim": ssim(ref, rec)}
    if lpips_fn is not None:
        out["lpips"] = lpips_fn(ref, rec)
    return out
