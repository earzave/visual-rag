"""Encoder global CLIP/SigLIP vía open_clip. Requiere el extra `ml`.

SigLIP: model_name="ViT-B-16-SigLIP", pretrained="webli".
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from .base import l2_normalize


class OpenClipEncoder:
    def __init__(self, model_name: str, pretrained: str, device: str | None = None,
                 batch_size: int = 64, num_workers: int = 4):
        import open_clip
        import torch

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.name = f"{model_name}-{pretrained}"
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dim = int(self.model.visual.output_dim)
        self._half = self.device == "cuda"

    def _autocast(self):
        return self._torch.autocast(device_type=self.device.split(":")[0], enabled=self._half)

    def _embed_tensor_batches(self, batches) -> np.ndarray:
        out = []
        with self._torch.no_grad(), self._autocast():
            for b in batches:
                f = self.model.encode_image(b.to(self.device))
                out.append(f.float().cpu().numpy())
        return l2_normalize(np.concatenate(out))

    def encode_paths(self, paths: Sequence[Path]) -> np.ndarray:
        torch = self._torch
        pre = self.preprocess

        class DS(torch.utils.data.Dataset):
            def __len__(self):
                return len(paths)

            def __getitem__(self, i):
                with Image.open(paths[i]) as im:
                    return pre(im.convert("RGB"))

        dl = torch.utils.data.DataLoader(DS(), batch_size=self.batch_size,
                                         num_workers=self.num_workers)
        return self._embed_tensor_batches(dl)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        torch = self._torch
        batches = (
            torch.stack([self.preprocess(im.convert("RGB")) for im in images[i : i + self.batch_size]])
            for i in range(0, len(images), self.batch_size)
        )
        return self._embed_tensor_batches(batches)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        with self._torch.no_grad(), self._autocast():
            for i in range(0, len(texts), 256):
                tok = self.tokenizer(list(texts[i : i + 256])).to(self.device)
                out.append(self.model.encode_text(tok).float().cpu().numpy())
        return l2_normalize(np.concatenate(out))
