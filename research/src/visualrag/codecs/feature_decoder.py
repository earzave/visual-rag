"""Decodificador de píxeles desde una grilla de features de parches (F4-T3). Requiere torch.

Entrada: (B, D, g, g) con g=16 (DINOv2-S/14 a 224 px). Salida: (B, 3, 224, 224) en [-1, 1].
NO se pudo ejecutar en el entorno de desarrollo: validar en tu máquina (hay un smoke test que se
saltea sin torch).
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def build_decoder(dim: int, hidden: int = 256, out_size: int = 224, grid: int = 16):
    import torch.nn as nn

    assert out_size % grid == 0
    up = out_size // grid  # 14

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(dim, hidden, 3, 1, 1), nn.GELU(),
                nn.ConvTranspose2d(hidden, hidden, 4, 2, 1), nn.GELU(),           # x2
                nn.Conv2d(hidden, hidden // 2, 3, 1, 1), nn.GELU(),
                nn.Upsample(scale_factor=up // 2, mode="bilinear", align_corners=False),  # x7
                nn.Conv2d(hidden // 2, hidden // 4, 3, 1, 1), nn.GELU(),
                nn.Conv2d(hidden // 4, 3, 3, 1, 1),
            )

        def forward(self, f):
            return self.net(f)

    return Decoder()


def to_grid(feats: np.ndarray, grid: int = 16):
    """(n, P, D) → tensor (n, D, g, g)."""
    import torch
    n, P, D = feats.shape
    return torch.from_numpy(feats.astype(np.float32)).view(n, grid, grid, D).permute(0, 3, 1, 2).contiguous()


def load_targets(paths: Sequence[Path], size: int = 224):
    import torch
    arr = []
    for p in paths:
        with Image.open(p) as im:
            arr.append(np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 127.5 - 1)
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2)


def train_decoder(feats: np.ndarray, paths: Sequence[Path], epochs: int = 20, batch: int = 32,
                  lr: float = 1e-3, seed: int = 0, device: str | None = None, size: int = 224):
    """Entrena con features ya decodificadas del codebook (lo que verá el decoder en producción)."""
    import torch
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dec = build_decoder(feats.shape[-1], out_size=size).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(paths))
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            x = to_grid(feats[idx]).to(device)
            y = load_targets([paths[i] for i in idx], size).to(device)
            loss = torch.nn.functional.l1_loss(dec(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(float(loss))
    return dec.eval(), losses


def n_params_bytes(model, bytes_per_param: int = 2) -> int:
    """Costo del decoder como bytes compartidos (FP16 por defecto)."""
    return sum(p.numel() for p in model.parameters()) * bytes_per_param
