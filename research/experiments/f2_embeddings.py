"""Fase 2: curva Recall@10 vs bytes por embedding (F2-T1..T4) y veredicto de H1.

Uso: python experiments/f2_embeddings.py --config configs/f2_embeddings.yaml [--max-images 500]
Salidas en results/f2/: f2_<encoder>.json, f2_curve.csv, f2_curve.png, f2_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from visualrag.eval.embedding_compression import evaluate_quantizer, h1_verdict, relative_to_baseline
from visualrag.eval.query_sets import build_query_sets, cached, load_split, prepare_inputs
from visualrag.quantization.embeddings import build
from visualrag.tracking import write_run


def build_encoder(spec: dict):
    from visualrag.encoders.openclip import OpenClipEncoder
    return OpenClipEncoder(spec["model_name"], spec["pretrained"])


def plot_curve(rows: list[dict], path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in rows:
        ax.scatter(r["bytes_per_vector"], r["rel_recall_text2img"], marker="^" if r["rerank"] else "o")
        ax.annotate(r["method"], (r["bytes_per_vector"], r["rel_recall_text2img"]), fontsize=6)
    ax.axhline(0.95, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("bytes por embedding (total, codebook amortizado)")
    ax.set_ylabel("Recall@10 relativo al FP32 (texto→imagen)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True


def main(encoder_factory=build_encoder) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f2_embeddings.yaml"))
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    k, out_dir = cfg["k"], Path(cfg["out_dir"])

    enc = encoder_factory(cfg["encoder"])
    inp = prepare_inputs(cfg, args.max_images)
    gallery, query_sets = build_query_sets(enc, inp, cfg)

    _, train_paths = load_split(cfg, cfg["train_split"], cfg["n_train"])
    train = cached(Path(cfg["cache_dir"]) / f"{enc.name}_train{len(train_paths)}.npy",
                   lambda: enc.encode_paths(train_paths))

    results: dict[str, dict] = {}
    for spec in cfg["methods"]:
        q = build(spec, enc.dim, cfg["seed"])
        results[q.name] = evaluate_quantizer(q, gallery, train, query_sets, k)
        if spec["method"] == "pq" and cfg.get("rerank_shortlist"):
            qr = build(spec, enc.dim, cfg["seed"])
            r = evaluate_quantizer(qr, gallery, train, query_sets, k, cfg["rerank_shortlist"])
            # el re-ranking requiere conservar los FP32: el almacenamiento suma ambos
            r["total_bytes_per_vector"] += enc.dim * 4
            results[q.name + "+rerank"] = r
    relative_to_baseline(results, "fp32", k)
    verdict = h1_verdict(results)

    rows = []
    for name, r in results.items():
        rows.append({"method": name, "rerank": name.endswith("+rerank"),
                     "bytes_per_vector": round(r["total_bytes_per_vector"], 2),
                     "compression": round(r["compression"], 2),
                     **{f"rel_recall_{s}": round(v["recall"], 4) for s, v in r["rel"].items()},
                     **{f"recall@{k}_{s}": round(m[f"recall@{k}"], 4) for s, m in r["sets"].items()}})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "f2_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plotted = plot_curve(rows, out_dir / "f2_curve.png")
    write_run(out_dir, f"f2_{enc.name}", cfg, cfg["seed"], {"methods": results, "h1": verdict},
              {"n_gallery": len(inp.ids), "n_train": len(train)})

    lines = ["# Fase 2: compresión de embeddings", "",
             f"Encoder: `{enc.name}` · galería: {len(inp.ids)} · entrenamiento: {len(train)}", "",
             "| método | bytes/emb (total) | compresión | rel. recall text2img | rel. recall jpeg50 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['bytes_per_vector']} | {r['compression']}× | "
                     f"{r.get('rel_recall_text2img', '-')} | {r.get('rel_recall_img2img_jpeg50', '-')} |")
    lines += ["", "## Veredicto H1", "", "```json", json.dumps(verdict, indent=2), "```"]
    if plotted:
        lines += ["", "![curva](f2_curve.png)"]
    (out_dir / "f2_report.md").write_text("\n".join(lines))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
