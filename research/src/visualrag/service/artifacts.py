"""Guardado/carga de los artefactos del codec (codebook, mapa ridge y decoder) para el servicio."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..eval.shared_codebook import RidgeMap
from ..quantization.codebooks import load_model, save_model
from .engine import CodeCodec


def save_codec(dir_: Path, model, ridge: RidgeMap) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    save_model(model, dir_ / "codebook.npz")
    np.savez(dir_ / "ridge.npz", w=ridge.w, mu_x=ridge.mu_x, mu_y=ridge.mu_y, alpha=ridge.alpha)


def load_ridge(path: Path) -> RidgeMap:
    z = np.load(path)
    r = RidgeMap(float(z["alpha"]))
    r.w, r.mu_x, r.mu_y = z["w"], z["mu_x"], z["mu_y"]
    return r


def load_codec(dir_: Path, patch_encoder, window: int = 8, stride: int = 4) -> CodeCodec:
    """Si existe `decoder.pt` se usa para reconstruir (requiere torch)."""
    model, ridge = load_model(dir_ / "codebook.npz"), load_ridge(dir_ / "ridge.npz")
    recon = None
    dec_path = dir_ / "decoder.pt"
    if dec_path.exists():
        import torch

        from ..codecs.feature_decoder import build_decoder, to_grid
        from PIL import Image
        dec = build_decoder(patch_encoder.dim)
        dec.load_state_dict(torch.load(dec_path, map_location="cpu"))
        dec.eval()

        def recon(feats: np.ndarray):
            with torch.no_grad():
                t = dec(to_grid(feats[None]))[0]
            return Image.fromarray(((t.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))
    return CodeCodec(patch_encoder, model, ridge, recon, window, stride)
