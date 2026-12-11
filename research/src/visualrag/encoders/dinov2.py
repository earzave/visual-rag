"""Features locales por parche con DINOv2 (F4-T1). Requiere torch + transformers.

A 224 px y patch 14 se obtienen 16×16=256 parches; con DINOv2-S/14 (dim 384) son 196 KB/imagen en
FP16. NO se pudo ejecutar en el entorno de desarrollo: validar en tu máquina.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


class Dinov2PatchEncoder:
    def __init__(self, model: str = "facebook/dinov2-small", size: int = 224, device: str | None = None,
                 batch_size: int = 64, num_workers: int = 4):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model).eval().to(self.device)
        self.size, self.batch_size, self.num_workers = size, batch_size, num_workers
        self.name = model.split("/")[-1] + f"_{size}"
        self.dim = int(self.model.config.hidden_size)
        g = size // int(self.model.config.patch_size)
        self.grid = (g, g)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _prep(self, im: Image.Image) -> np.ndarray:
        a = np.asarray(im.convert("RGB").resize((self.size, self.size), Image.BICUBIC), dtype=np.float32) / 255.0
        return ((a - self.mean) / self.std).transpose(2, 0, 1)

    def _run(self, batch: list[np.ndarray]) -> np.ndarray:
        x = self.torch.from_numpy(np.stack(batch)).to(self.device)
        with self.torch.no_grad():
            h = self.model(pixel_values=x).last_hidden_state[:, 1:]  # sin CLS
        return h.half().cpu().numpy()

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return np.concatenate([self._run([self._prep(im) for im in images[s : s + self.batch_size]])
                               for s in range(0, len(images), self.batch_size)])

    def encode_paths(self, paths: Sequence[Path]) -> np.ndarray:
        outs = []
        for s in range(0, len(paths), self.batch_size):
            batch = []
            for p in paths[s : s + self.batch_size]:
                with Image.open(p) as im:
                    batch.append(self._prep(im))
            outs.append(self._run(batch))
        return np.concatenate(outs)
