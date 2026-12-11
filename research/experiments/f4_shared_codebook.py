"""Fase 4: codebooks compartidos sobre features locales (F4-T1, T2, T4, T5, T6).

Para cada método y semilla: entrena el codebook con `train_pool`, codifica la galería, mide el error
en espacio de features, reconstruye un embedding CLIP desde los códigos (ridge) y evalúa la búsqueda
con las mismas consultas del baseline; calcula bytes totales (codebook amortizado) y compara con el
baseline separado (JPEG + embedding FP32). La calidad de pixeles (H2) la aporta f4_decoder.py.
Salidas: results/f4/f4_<patch>.json, f4_summary.csv, f4_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from visualrag.eval.metrics import aggregate
from visualrag.eval.query_sets import build_query_sets, cached, load_split, prepare_inputs
from visualrag.eval.search_eval import exact_search
from visualrag.eval.shared_codebook import (RidgeMap, feature_error, h3_verdict, pool_patches,
                                            search_from_codes, total_bytes_per_image)
from visualrag.eval.storage import measure_storage
from visualrag.quantization.codebooks import entropy_bits_per_patch, fit_method
from visualrag.tracking import write_run


def build_clip(spec):
    from visualrag.encoders.openclip import OpenClipEncoder
    return OpenClipEncoder(spec["model_name"], spec["pretrained"])


def build_patch(spec):
    from visualrag.encoders.dinov2 import Dinov2PatchEncoder
    return Dinov2PatchEncoder(spec["model"], spec["size"])


def decode_pool(ed, patches: np.ndarray, chunk: int = 256):
    """Codifica/decodifica por chunks de imágenes. Devuelve pooled (n,D), codes (n*P,c), err parcial."""
    pooled, codes, errs = [], [], []
    for s in range(0, len(patches), chunk):
        p = patches[s : s + chunk]
        n, P, D = p.shape
        flat = p.reshape(-1, D).astype(np.float32)
        c, dec = ed(flat)
        pooled.append(dec.reshape(n, P, D).mean(axis=1))
        codes.append(c)
        errs.append(feature_error(flat, dec))
    err = {k: float(np.mean([e[k] for e in errs])) for k in errs[0]}
    return np.concatenate(pooled), np.concatenate(codes), err


def main(clip_factory=build_clip, patch_factory=build_patch) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f4_shared_codebook.yaml"))
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    k, out_dir, cache = cfg["k"], Path(cfg["out_dir"]), Path(cfg["cache_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    clip, penc = clip_factory(cfg["clip"]), patch_factory(cfg["patch"])
    inp = prepare_inputs(cfg, a.max_images)
    gallery_clip, qsets = build_query_sets(clip, inp, cfg)
    n_gal, P, D = len(inp.ids), penc.grid[0] * penc.grid[1], penc.dim

    _, train_paths = load_split(cfg, cfg["train_split"], cfg["n_train_images"])
    clip_train = cached(cache / f"{clip.name}_train{len(train_paths)}.npy", lambda: clip.encode_paths(train_paths))
    patch_train = cached(cache / f"{penc.name}_train{len(train_paths)}.npy", lambda: penc.encode_paths(train_paths))
    patch_gal = cached(cache / f"{penc.name}_{n_gal}_gallery.npy", lambda: penc.encode_paths(inp.paths))

    # baseline separado: JPEG recomprimido + embedding FP32 (contabilidad completa)
    stor = measure_storage(inp.paths, clip.dim, qualities=[cfg["baseline_jpeg_quality"]], n_sample=500, seed=cfg["seed"])
    jpeg_bytes = stor["bytes_per_image_recompressed_mean"][f"jpeg_q{cfg['baseline_jpeg_quality']}"]
    base_metrics = {qs.name: aggregate(exact_search(gallery_clip, qs.vectors, k, qs.exclude), qs.qrels, k)
                    for qs in qsets}
    baseline = {"metrics": base_metrics, "total_bytes": jpeg_bytes + clip.dim * 4,
                "jpeg_bytes": jpeg_bytes, "embedding_bytes": clip.dim * 4}

    rng = np.random.default_rng(cfg["seed"])
    flat_all = patch_train.reshape(-1, D)
    sel = rng.choice(len(flat_all), min(cfg["n_train_patches"], len(flat_all)), replace=False)
    train_flat = flat_all[np.sort(sel)].astype(np.float32)

    # cota superior: mapa a CLIP desde features sin cuantizar
    ridge_ub = RidgeMap(cfg["ridge_alpha"]).fit(pool_patches(patch_train), clip_train)
    ub = search_from_codes(ridge_ub.predict(pool_patches(patch_gal)), qsets, k)

    runs = []
    for spec in cfg["methods"]:
        per_seed = []
        for seed in cfg["seeds"]:
            model, ed, ks = fit_method(spec, train_flat, seed)
            tr_pooled, _, _ = decode_pool(ed, patch_train)
            ridge = RidgeMap(cfg["ridge_alpha"]).fit(tr_pooled, clip_train)
            g_pooled, codes, ferr = decode_pool(ed, patch_gal)
            metrics = search_from_codes(ridge.predict(g_pooled), qsets, k)
            ent = entropy_bits_per_patch(codes, ks)
            acct = total_bytes_per_image(model.bits_per_patch, P, model.shared_bytes, n_gal, ridge.shared_bytes)
            acct_ent = total_bytes_per_image(ent, P, model.shared_bytes, n_gal, ridge.shared_bytes)
            per_seed.append({"seed": seed, "feature_error": ferr, "metrics": metrics, "bits_per_patch": model.bits_per_patch,
                             "entropy_bits_per_patch": ent, "bytes": acct, "bytes_entropy_coded": acct_ent})
        name = model.name
        mean_total = float(np.mean([r["bytes"]["total"] for r in per_seed]))
        agg = {s: {m: [float(np.mean([r["metrics"][s][m] for r in per_seed])),
                       float(np.std([r["metrics"][s][m] for r in per_seed]))]
                   for m in (f"recall@{k}", f"ndcg@{k}", f"mrr@{k}")} for s in per_seed[0]["metrics"]}
        shared = {"metrics": {s: {f"recall@{k}": v[f"recall@{k}"][0]} for s, v in agg.items()}, "total_bytes": mean_total}
        runs.append({"method": name, "spec": spec, "mean_total_bytes": mean_total,
                     "mean_bytes_entropy_coded": float(np.mean([r["bytes_entropy_coded"]["total"] for r in per_seed])),
                     "feature_error": {m: float(np.mean([r["feature_error"][m] for r in per_seed])) for m in per_seed[0]["feature_error"]},
                     "search": agg, "h3": h3_verdict(shared, baseline, k=k), "per_seed": per_seed})

    write_run(out_dir, f"f4_{penc.name}", cfg, cfg["seed"],
              {"baseline": baseline, "unquantized_ridge_upper_bound": ub, "methods": runs},
              {"n_gallery": n_gal, "n_train_images": len(train_paths), "patches_per_image": P, "dim": D})
    cols = ["method", "mean_total_bytes", "mean_bytes_entropy_coded", "rel_mse", "cosine",
            f"recall@{k}_text2img", f"recall@{k}_img2img_jpeg50", "bytes_ratio_vs_baseline", "recall_ok"]
    with open(out_dir / "f4_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in runs:
            w.writerow([r["method"], round(r["mean_total_bytes"], 1), round(r["mean_bytes_entropy_coded"], 1),
                        round(r["feature_error"]["rel_mse"], 4), round(r["feature_error"]["cosine"], 4),
                        round(r["search"]["text2img"][f"recall@{k}"][0], 4),
                        round(r["search"]["img2img_jpeg50"][f"recall@{k}"][0], 4),
                        round(r["h3"]["bytes_ratio"], 3), r["h3"]["recall_ok"]])
    lines = ["# Fase 4: diccionario compartido", "",
             f"Baseline separado: {baseline['total_bytes']:.0f} B/imagen (JPEG q{cfg['baseline_jpeg_quality']} + embedding FP32). "
             f"Recall@10 baseline text2img = {base_metrics['text2img'][f'recall@{k}']:.4f}.", "",
             "H3 queda **pendiente** de la calidad de reconstrucción (ejecutar `f4_decoder.py`).", "",
             "| método | bytes/imagen | ratio vs baseline | rel. MSE | recall@k text2img | ok recall |",
             "| --- | ---: | ---: | ---: | ---: | :---: |"]
    for r in runs:
        lines.append(f"| {r['method']} | {r['mean_total_bytes']:.0f} | {r['h3']['bytes_ratio']:.2f}× | "
                     f"{r['feature_error']['rel_mse']:.3f} | {r['search']['text2img'][f'recall@{k}'][0]:.3f} | "
                     f"{'sí' if r['h3']['recall_ok'] else 'no'} |")
    (out_dir / "f4_report.md").write_text("\n".join(lines))
    print(json.dumps([{r["method"]: r["h3"]["supported"]} for r in runs]))


if __name__ == "__main__":
    main()
