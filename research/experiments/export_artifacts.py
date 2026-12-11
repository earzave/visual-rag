"""Exporta los artefactos del codec para el servicio (carpeta ../artifacts): codebook.npz, ridge.npz y,
con --decoder (requiere torch), decoder.pt. Usa los features cacheados por f4_shared_codebook.py.

Uso: python experiments/export_artifacts.py --method vq_k4096 [--decoder]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from visualrag.eval.query_sets import cached, load_split
from visualrag.eval.shared_codebook import RidgeMap
from visualrag.quantization.codebooks import adapter, fit_method
from visualrag.service.artifacts import save_codec


def build_clip(spec):
    from visualrag.encoders.openclip import OpenClipEncoder
    return OpenClipEncoder(spec["model_name"], spec["pretrained"])


def build_patch(spec):
    from visualrag.encoders.dinov2 import Dinov2PatchEncoder
    return Dinov2PatchEncoder(spec["model"], spec["size"])


def main(clip_factory=build_clip, patch_factory=build_patch) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f4_shared_codebook.yaml"))
    ap.add_argument("--method", required=True, help="nombre, p. ej. vq_k4096 o rvq_1024x1024x1024")
    ap.add_argument("--out", type=Path, default=Path("../artifacts"))
    ap.add_argument("--decoder", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    cache = Path(cfg["cache_dir"])
    clip, penc = clip_factory(cfg["clip"]), patch_factory(cfg["patch"])
    _, train_paths = load_split(cfg, cfg["train_split"], cfg["n_train_images"])
    clip_train = cached(cache / f"{clip.name}_train{len(train_paths)}.npy", lambda: clip.encode_paths(train_paths))
    patch_train = cached(cache / f"{penc.name}_train{len(train_paths)}.npy", lambda: penc.encode_paths(train_paths))
    n, P, D = patch_train.shape
    rng = np.random.default_rng(cfg["seed"])
    flat = patch_train.reshape(-1, D)
    train_flat = flat[np.sort(rng.choice(len(flat), min(cfg["n_train_patches"], len(flat)), replace=False))].astype(np.float32)

    spec = next((s for s in cfg["methods"] if fit_method(s, train_flat[:2000], 0)[0].name == a.method), None)
    if spec is None:
        raise SystemExit(f"método {a.method!r} no está en la config")
    model, _, _ = fit_method(spec, train_flat, cfg["seeds"][0])
    enc, dec = adapter(model)
    decoded = np.stack([dec(enc(patch_train[i].astype(np.float32))).mean(0) for i in range(n)])
    ridge = RidgeMap(cfg["ridge_alpha"]).fit(decoded, clip_train)
    save_codec(a.out, model, ridge)
    if a.decoder:
        import torch

        from visualrag.codecs.feature_decoder import train_decoder
        feats = np.stack([dec(enc(patch_train[i].astype(np.float32))) for i in range(n)])
        net, _ = train_decoder(feats, train_paths, cfg["decoder"]["epochs"], seed=cfg["seeds"][0])
        torch.save(net.state_dict(), a.out / "decoder.pt")
    print(f"artefactos de {a.method} en {a.out}")


if __name__ == "__main__":
    main()
