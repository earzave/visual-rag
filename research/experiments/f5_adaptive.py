"""Fase 5: ¿asignar más bits a regiones relevantes mejora el compromiso tamaño/calidad/búsqueda? (H4)

Compara RVQ uniforme (1..L niveles) contra RVQ adaptativo (más niveles en parches relevantes) a igual
tamaño, con tres mapas de relevancia (distinctiveness, bbox_oracle y random como control). Todo el
tamaño cuenta: códigos, mapa de niveles (información lateral), codebooks y mapa a CLIP amortizados.
Salidas: results/f5/f5_<patch>.json, f5_summary.csv, f5_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from visualrag.data.relevance_maps import bbox_mask, load_boxes, scores_for
from visualrag.eval.adaptive import build_region_queries, h4_verdict, window_max_search, window_pool
from visualrag.eval.metrics import aggregate
from visualrag.eval.query_sets import build_query_sets, cached, load_split, prepare_inputs
from visualrag.eval.search_eval import exact_search
from visualrag.eval.shared_codebook import RidgeMap, search_from_codes, total_bytes_per_image
from visualrag.quantization.adaptive import allocate_levels, bits_for_levels, decode_with_levels, side_info_bits
from visualrag.quantization.codebooks import RVQ
from visualrag.tracking import write_run


def build_clip(spec):
    from visualrag.encoders.openclip import OpenClipEncoder
    return OpenClipEncoder(spec["model_name"], spec["pretrained"])


def build_patch(spec):
    from visualrag.encoders.dinov2 import Dinov2PatchEncoder
    return Dinov2PatchEncoder(spec["model"], spec["size"])


def encode_full(rvq: RVQ, patches: np.ndarray, chunk: int = 256) -> np.ndarray:
    n, P, D = patches.shape
    out = [rvq.encode(patches[s : s + chunk].reshape(-1, D).astype(np.float32)) for s in range(0, n, chunk)]
    return np.concatenate(out).reshape(n, P, -1)


def process(rvq, patches, codes, levels, mask, grid, win, stride, want_windows, chunk=256):
    """Decodifica por chunks y devuelve vectores pooleados, ventanas y errores dentro/fuera de la región."""
    n, P, D = patches.shape
    pooled, wins, e_in, e_out, e_all = [], [], [], [], []
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        c, l = codes[sl], levels[sl]
        m = len(c)
        dec = decode_with_levels(rvq, c.reshape(m * P, -1), l.reshape(-1)).reshape(m, P, D)
        orig = patches[sl].astype(np.float32)
        se = ((orig - dec) ** 2).sum(-1)
        e_all.append(se.mean(1))
        inside = mask[sl] > 0.5
        e_in.append(np.where(inside.any(1), (se * inside).sum(1) / np.maximum(inside.sum(1), 1), np.nan))
        e_out.append(np.where((~inside).any(1), (se * ~inside).sum(1) / np.maximum((~inside).sum(1), 1), np.nan))
        pooled.append(dec.mean(1))
        if want_windows:
            wins.append(window_pool(dec, grid, win, stride))
    var = float(((patches.astype(np.float32) - patches.astype(np.float32).mean((0, 1))) ** 2).sum(-1).mean())
    return {"pooled": np.concatenate(pooled), "windows": np.concatenate(wins) if want_windows else None,
            "rel_mse": float(np.concatenate(e_all).mean() / var),
            "rel_mse_in_region": float(np.nanmean(np.concatenate(e_in)) / var),
            "rel_mse_out_region": float(np.nanmean(np.concatenate(e_out)) / var)}


def main(clip_factory=build_clip, patch_factory=build_patch) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f5_adaptive.yaml"))
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    k, out_dir, cache = cfg["k"], Path(cfg["out_dir"]), Path(cfg["cache_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    clip, penc = clip_factory(cfg["clip"]), patch_factory(cfg["patch"])
    inp = prepare_inputs(cfg, a.max_images)
    gallery_clip, qsets = build_query_sets(clip, inp, cfg)
    boxes = load_boxes(Path(cfg["coco_root"]))
    region_qs = build_region_queries(clip, inp.paths, inp.ids, boxes, cfg["n_region_queries"], cfg["seed"])
    n_gal, grid = len(inp.ids), tuple(penc.grid)
    P, D = grid[0] * grid[1], penc.dim

    train_names, train_paths = load_split(cfg, cfg["train_split"], cfg["n_train_images"])
    from visualrag.data.coco_meta import image_id_from_name
    train_ids = [image_id_from_name(n) for n in train_names]
    clip_train = cached(cache / f"{clip.name}_train{len(train_paths)}.npy", lambda: clip.encode_paths(train_paths))
    patch_train = cached(cache / f"{penc.name}_train{len(train_paths)}.npy", lambda: penc.encode_paths(train_paths))
    patch_gal = cached(cache / f"{penc.name}_{n_gal}_gallery.npy", lambda: penc.encode_paths(inp.paths))

    base = {"region2img": aggregate(exact_search(gallery_clip, region_qs.vectors, k, region_qs.exclude), region_qs.qrels, k),
            **{qs.name: aggregate(exact_search(gallery_clip, qs.vectors, k, qs.exclude), qs.qrels, k) for qs in qsets}}

    rng = np.random.default_rng(cfg["seed"])
    flat = patch_train.reshape(-1, D)
    train_flat = flat[np.sort(rng.choice(len(flat), min(cfg["n_train_patches"], len(flat)), replace=False))].astype(np.float32)
    gal_mask = np.stack([bbox_mask(boxes.get(i), grid) for i in inp.ids])
    L = len(cfg["rvq"]["ks"])
    side_fixed = side_info_bits(L)["fixed"]

    by_cfg: dict[str, list[dict]] = {}
    for seed in cfg["seeds"]:
        rvq = RVQ(cfg["rvq"]["ks"], seed).fit(train_flat)
        codes_tr, codes_ga = encode_full(rvq, patch_train), encode_full(rvq, patch_gal)

        def evaluate(name: str, lv_tr: np.ndarray, lv_ga: np.ndarray, adaptive: bool):
            ptr = process(rvq, patch_train, codes_tr, lv_tr, np.zeros((len(lv_tr), P)), grid, cfg["window"], cfg["stride"], False)
            ridge = RidgeMap(cfg["ridge_alpha"]).fit(ptr["pooled"], clip_train)
            pga = process(rvq, patch_gal, codes_ga, lv_ga, gal_mask, grid, cfg["window"], cfg["stride"], True)
            metrics = search_from_codes(ridge.predict(pga["pooled"]), qsets, k)
            W = pga["windows"]
            wv = ridge.predict(W.reshape(-1, W.shape[-1])).reshape(W.shape[0], W.shape[1], -1)
            metrics["region2img"] = aggregate(window_max_search(region_qs.vectors, wv, k, region_qs.exclude), region_qs.qrels, k)
            metrics["region2img_global"] = aggregate(
                exact_search(ridge.predict(pga["pooled"]), region_qs.vectors, k, region_qs.exclude), region_qs.qrels, k)
            code_bits = bits_for_levels(rvq, lv_ga)
            side = side_fixed if adaptive else 0
            acct = total_bytes_per_image(code_bits + side, P, rvq.shared_bytes, n_gal, ridge.shared_bytes)
            by_cfg.setdefault(name, []).append({
                "seed": seed, "bytes": acct["total"], "code_bits_per_patch": code_bits, "side_bits_per_patch": side,
                "rel_mse": pga["rel_mse"], "rel_mse_in_region": pga["rel_mse_in_region"],
                "rel_mse_out_region": pga["rel_mse_out_region"], "metrics": metrics})

        for lvl in range(1, L + 1):
            evaluate(f"uniform_l{lvl}", np.full((len(patch_train), P), lvl), np.full((n_gal, P), lvl), False)
        for rel in cfg["relevance"]:
            s_tr = scores_for(rel, train_ids, patch_train, boxes, grid, seed)
            s_ga = scores_for(rel, inp.ids, patch_gal, boxes, grid, seed)
            for fr in cfg["fractions"]:
                evaluate(f"adaptive_{rel}_{'-'.join(f'{int(x*100)}' for x in fr)}",
                         allocate_levels(s_tr, fr), allocate_levels(s_ga, fr), True)

    def mean_metric(name, which, m):
        return [r["metrics"][which][m] for r in by_cfg[name]]

    verdicts = {}
    for which in ("region2img", "text2img"):
        mname = f"recall@{k}"
        ad, un = {}, {}
        for name in by_cfg:
            if not name.startswith("adaptive_"):
                continue
            a_vals, u_vals = [], []
            for si in range(len(cfg["seeds"])):
                xs = [by_cfg[f"uniform_l{l}"][si]["bytes"] for l in range(1, L + 1)]
                ys = [by_cfg[f"uniform_l{l}"][si]["metrics"][which][mname] for l in range(1, L + 1)]
                a_vals.append(by_cfg[name][si]["metrics"][which][mname])
                u_vals.append(float(np.interp(by_cfg[name][si]["bytes"], xs, ys)))
            ad[name], un[name] = a_vals, u_vals
        verdicts[which] = h4_verdict(ad, un)

    summary = {n: {"mean_bytes": float(np.mean([r["bytes"] for r in rs])),
                   "rel_mse_in_region": float(np.mean([r["rel_mse_in_region"] for r in rs])),
                   "rel_mse_out_region": float(np.mean([r["rel_mse_out_region"] for r in rs])),
                   **{f"{w}_recall": [float(np.mean(mean_metric(n, w, f"recall@{k}"))), float(np.std(mean_metric(n, w, f"recall@{k}")))]
                      for w in ("region2img", "region2img_global", "text2img")}} for n, rs in by_cfg.items()}
    write_run(out_dir, f"f5_{penc.name}", cfg, cfg["seed"],
              {"baseline_uncompressed": base, "configs": by_cfg, "summary": summary, "h4": verdicts},
              {"n_gallery": n_gal, "levels": L})
    with open(out_dir / "f5_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "bytes", "region2img_recall", "region2img_std", "text2img_recall", "mse_in", "mse_out"])
        for n, s in summary.items():
            w.writerow([n, round(s["mean_bytes"], 1), round(s["region2img_recall"][0], 4), round(s["region2img_recall"][1], 4),
                        round(s["text2img_recall"][0], 4), round(s["rel_mse_in_region"], 4), round(s["rel_mse_out_region"], 4)])
    lines = ["# Fase 5: compresión adaptativa", "",
             "H4 se evalúa con la métrica primaria `region2img` (y `text2img` como secundaria), al mismo tamaño (uniforme interpolado), en todas las semillas.", "",
             "| config | bytes | region→img recall | text→img recall | MSE en región | MSE fuera |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for n, s in summary.items():
        lines.append(f"| {n} | {s['mean_bytes']:.0f} | {s['region2img_recall'][0]:.3f} ± {s['region2img_recall'][1]:.3f} | "
                     f"{s['text2img_recall'][0]:.3f} | {s['rel_mse_in_region']:.3f} | {s['rel_mse_out_region']:.3f} |")
    lines += ["", "## Veredicto H4", "", "```json", json.dumps(verdicts, indent=2), "```"]
    (out_dir / "f5_report.md").write_text("\n".join(lines))
    print(json.dumps({w: {n: v["supported"] for n, v in vs.items()} for w, vs in verdicts.items()}))


if __name__ == "__main__":
    main()
