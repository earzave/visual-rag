"""Modelos preentrenados de CompressAI (F3-T2). Requiere torch + compressai y descarga de pesos.

El tamaño es la suma de los bytes de los strings del bitstream (sin entropy-coding extra). No se
suman los pesos del modelo: son un costo fijo igual para todas las imágenes, como un códec.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from ..eval.quality import Lpips, all_metrics


class CompressAICodec:
    def __init__(self, model: str = "bmshj2018-hyperprior", quality: int = 3, device: str | None = None):
        import torch
        from compressai.zoo import image_models
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = image_models[model](quality=quality, pretrained=True).eval().to(self.device)
        self.net.update(force=True)
        self.name = f"{model}_q{quality}"

    def _pad(self, x):
        _, _, h, w = x.shape
        ph, pw = (64 - h % 64) % 64, (64 - w % 64) % 64
        return self.torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate"), (h, w)

    def roundtrip(self, im: Image.Image) -> tuple[int, Image.Image, float, float]:
        t = self.torch
        x = t.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
        x = x.permute(2, 0, 1)[None].to(self.device)
        x, (h, w) = self._pad(x)
        with t.no_grad():
            t0 = time.perf_counter()
            out = self.net.compress(x)
            t1 = time.perf_counter()
            rec = self.net.decompress(out["strings"], out["shape"])["x_hat"][..., :h, :w].clamp(0, 1)
            t2 = time.perf_counter()
        size = sum(len(s) for group in out["strings"] for s in group)
        arr = (rec[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return size, Image.fromarray(arr), t1 - t0, t2 - t1

    def features(self, im: Image.Image) -> np.ndarray:
        """Latente `y` con pooling global (para F3-T5: ¿sirven para buscar por sí solas?)."""
        t = self.torch
        x = t.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
        x = x.permute(2, 0, 1)[None].to(self.device)
        x, _ = self._pad(x)
        with t.no_grad():
            y = self.net.g_a(x)
        v = y.mean(dim=(2, 3))[0].cpu().numpy()
        return v / max(float(np.linalg.norm(v)), 1e-12)


def sweep(paths: Sequence[Path], codec: CompressAICodec, lpips_fn: Lpips | None = None) -> dict:
    acc: dict[str, list[float]] = {}
    for p in paths:
        with Image.open(p) as im:
            ref = im.convert("RGB")
        size, dec, te, td = codec.roundtrip(ref)
        row = {"bytes": size, "bpp": 8.0 * size / (ref.width * ref.height), "t_encode_s": te,
               "t_decode_s": td, **all_metrics(ref, dec, lpips_fn)}
        for k, v in row.items():
            acc.setdefault(k, []).append(v)
    mean = {k: float(np.mean(v)) for k, v in acc.items()}
    return {"method": codec.name, "family": "compressai", "param": codec.name, **mean, "n_images": len(paths)}
