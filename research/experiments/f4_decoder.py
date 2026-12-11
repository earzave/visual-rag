"""F4-T3/T5: decodificador de píxeles sobre los códigos y veredictos H2/H3 finales.

Para cada método elegido (`decoder.methods` en la config, por nombre) y semilla: reentrena el codebook
con la misma semilla que f4_shared_codebook.py, entrena el decoder con features decodificadas del
codebook, reconstruye imágenes de la galería a 224×224 y mide PSNR/SSIM/LPIPS. Compara con la curva
JPEG/WebP a 224×224 de la Fase 3 (`family == jpeg_224`) al mismo tamaño en bytes (H2) y combina con
el resultado de búsqueda de f4_shared_codebook.py para el veredicto H3.

Requiere torch (+ lpips opcional). NO se pudo ejecutar en el entorno de desarrollo: validar en tu máquina.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from visualrag.codecs.feature_decoder import load_targets, n_params_bytes, to_grid, train_decoder
from visualrag.eval.quality import Lpips, all_metrics
from visualrag.eval.query_sets import cached, load_split, prepare_inputs
from visualrag.eval.shared_codebook import h2_verdict, h3_verdict, total_bytes_per_image
from visualrag.quantization.codebooks import fit_method
from visualrag.tracking import write_run


def _img(t):
    a = ((t.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a)


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f4_shared_codebook.yaml"))
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    dcfg, out_dir, cache = cfg["decoder"], Path(cfg["out_dir"]), Path(cfg["cache_dir"])
    inp = prepare_inputs(cfg, a.max_images)
    n_gal = len(inp.ids)
    patch_name = cfg["patch"]["model"].split("/")[-1] + f"_{cfg['patch']['size']}"
    _, train_paths = load_split(cfg, cfg["train_split"], cfg["n_train_images"])
    patch_train = np.load(cache / f"{patch_name}_train{len(train_paths)}.npy")
    patch_gal = np.load(cache / f"{patch_name}_{n_gal}_gallery.npy")
    f4 = json.loads((out_dir / f"f4_{patch_name}.json").read_text())["metrics"]
    f3 = list(csv.DictReader(open(Path(dcfg["f3_curves"]))))
    jpeg_curve = [{"bytes": float(r["bytes"]), "ssim": float(r["ssim"]),
                   **({"lpips": float(r["lpips"])} if r.get("lpips") else {})}
                  for r in f3 if r["family"] == "jpeg_224"]
    try:
        lp = Lpips()
    except ImportError:
        lp = None

    n, P, D = patch_train.shape
    rng = np.random.default_rng(cfg["seed"])
    flat = patch_train.reshape(-1, D)
    train_flat = flat[np.sort(rng.choice(len(flat), min(cfg["n_train_patches"], len(flat)), replace=False))].astype(np.float32)
    eval_idx = np.sort(rng.choice(n_gal, min(dcfg["n_eval"], n_gal), replace=False))

    results = []
    for spec in cfg["methods"]:
        name = fit_method(spec, train_flat[:2000], 0)[0].name
        if name not in dcfg["methods"]:
            continue
        pts = []
        for seed in cfg["seeds"]:
            model, ed, _ = fit_method(spec, train_flat, seed)
            dec_train = ed(patch_train.reshape(-1, D).astype(np.float32))[1].reshape(n, P, D)
            decoder, losses = train_decoder(dec_train, train_paths, dcfg["epochs"], seed=seed)
            dev = next(decoder.parameters()).device
            mets: dict[str, list[float]] = {}
            with torch.no_grad():
                for i in eval_idx:
                    f = ed(patch_gal[i].astype(np.float32))[1][None]
                    rec = decoder(to_grid(f).to(dev))[0]
                    ref = load_targets([inp.paths[i]])[0]
                    for k, v in all_metrics(_img(ref), _img(rec), lp).items():
                        mets.setdefault(k, []).append(v)
            acct = total_bytes_per_image(model.bits_per_patch, P, model.shared_bytes, n_gal, n_params_bytes(decoder))
            pts.append({"method": f"{name}_s{seed}", "bytes": acct["total"], **{k: float(np.mean(v)) for k, v in mets.items()},
                        "final_train_l1": losses[-1]})
        h2 = h2_verdict(pts, jpeg_curve) if jpeg_curve else {"supported": None, "note": "falta jpeg_224 en f3_curves.csv"}
        m4 = next(r for r in f4["methods"] if r["method"] == name)
        shared = {"metrics": {s: {f"recall@{cfg['k']}": v[f"recall@{cfg['k']}"][0]} for s, v in m4["search"].items()},
                  "total_bytes": m4["mean_total_bytes"], "recon_not_worse": h2["supported"]}
        h3 = h3_verdict(shared, f4["baseline"], k=cfg["k"])
        results.append({"method": name, "points": pts, "h2": h2, "h3": h3})
    write_run(out_dir, f"f4_decoder_{patch_name}", cfg, cfg["seed"], {"results": results},
              {"n_eval": len(eval_idx)})
    print(json.dumps([{r["method"]: {"H2": r["h2"]["supported"], "H3": r["h3"]["supported"]}} for r in results]))


if __name__ == "__main__":
    main()
