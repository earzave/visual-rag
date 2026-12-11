"""VQ-VAE pequeño (F3-T3). Requiere torch.

Latente a 1/8 de resolución; cada posición guarda un índice de un codebook de K entradas
(EMA, sin pérdida de codebook). Tamaño en bits = posiciones × log2(K) (código de longitud fija)
más una estimación de entropía empírica sobre el conjunto de prueba.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def _torch():
    import torch
    return torch


def build_model(codebook_size: int = 512, dim: int = 64, hidden: int = 128, beta: float = 0.25,
                decay: float = 0.99):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class EMAQuantizer(nn.Module):
        def __init__(self):
            super().__init__()
            self.K, self.D, self.beta, self.decay = codebook_size, dim, beta, decay
            self.register_buffer("embed", torch.randn(codebook_size, dim) * 0.1)
            self.register_buffer("cluster_size", torch.ones(codebook_size))
            self.register_buffer("embed_avg", self.embed.clone())

        def forward(self, z):  # z: B,D,H,W
            b, d, h, w = z.shape
            flat = z.permute(0, 2, 3, 1).reshape(-1, d)
            dist = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t()
                    + self.embed.pow(2).sum(1)[None])
            idx = dist.argmin(1)
            onehot = F.one_hot(idx, self.K).type(flat.dtype)
            q = (onehot @ self.embed).view(b, h, w, d).permute(0, 3, 1, 2)
            if self.training:
                with torch.no_grad():
                    self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                    self.embed_avg.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                    n = self.cluster_size.sum()
                    cs = (self.cluster_size + 1e-5) / (n + self.K * 1e-5) * n
                    self.embed.copy_(self.embed_avg / cs[:, None])
                    # reinicia códigos muertos con muestras del batch
                    dead = self.cluster_size < 1e-2
                    if dead.any():
                        pick = flat[torch.randint(0, flat.size(0), (int(dead.sum()),), device=flat.device)]
                        self.embed[dead] = pick
                        self.embed_avg[dead] = pick
                        self.cluster_size[dead] = 1.0
            commit = self.beta * F.mse_loss(z, q.detach())
            q = z + (q - z).detach()
            return q, commit, idx.view(b, h, w)

    class VQVAE(nn.Module):
        def __init__(self):
            super().__init__()
            def down(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.ReLU())
            def up(i, o):
                return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.ReLU())
            self.enc = nn.Sequential(down(3, hidden // 2), down(hidden // 2, hidden), down(hidden, hidden),
                                     nn.Conv2d(hidden, dim, 1))
            self.quant = EMAQuantizer()
            self.dec = nn.Sequential(nn.Conv2d(dim, hidden, 3, 1, 1), nn.ReLU(), up(hidden, hidden),
                                     up(hidden, hidden // 2), up(hidden // 2, 3 * 4), nn.Conv2d(12, 3, 3, 1, 1))
            self.codebook_size, self.dim = codebook_size, dim

        def forward(self, x):
            q, commit, idx = self.quant(self.enc(x))
            return self.dec(q), commit, idx

        def decode_indices(self, idx):
            q = self.quant.embed[idx].permute(0, 3, 1, 2)
            return self.dec(q)

    return VQVAE()


def load_batch(paths: Sequence[Path], size: int):
    torch = _torch()
    arrs = []
    for p in paths:
        with Image.open(p) as im:
            arrs.append(np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 127.5 - 1)
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)


def train(paths: Sequence[Path], size: int = 128, epochs: int = 5, batch: int = 32, lr: float = 2e-4,
          seed: int = 0, device: str | None = None, **model_kw):
    torch = _torch()
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(**model_kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        order = rng.permutation(len(paths))
        model.train()
        for s in range(0, len(order), batch):
            x = load_batch([paths[i] for i in order[s : s + batch]], size).to(device)
            rec, commit, _ = model(x)
            loss = torch.nn.functional.mse_loss(rec, x) + commit
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist.append(float(loss))
    return model.eval(), hist


def bits_per_image(idx: np.ndarray, codebook_size: int) -> tuple[float, float]:
    """(bits longitud fija, bits con entropía empírica de los índices del conjunto)."""
    fixed = idx[0].size * math.log2(codebook_size)
    counts = np.bincount(idx.ravel(), minlength=codebook_size).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    entropy = float(-(p * np.log2(p)).sum()) * idx[0].size
    return fixed, entropy
