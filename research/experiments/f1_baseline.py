"""Fase 1: baseline de búsqueda (F1-T2..T5).

Para cada encoder configurado: embebe la galería de prueba, arma las consultas
(texto→imagen, imagen→imagen por categorías y por transformaciones), indexa en Qdrant,
evalúa y guarda results/f1/f1_<encoder>.json. Mide además el almacenamiento (F1-T5).

Uso: python experiments/f1_baseline.py --config configs/f1_baseline.yaml [--max-images 500]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from visualrag.eval.query_sets import build_query_sets, prepare_inputs
from visualrag.eval.search_eval import evaluate_query_sets
from visualrag.eval.storage import measure_storage
from visualrag.index.qdrant_index import GlobalIndex, collection_name, make_client
from visualrag.tracking import write_run


def build_encoder(spec: dict):
    from visualrag.encoders.openclip import OpenClipEncoder
    return OpenClipEncoder(spec["model_name"], spec["pretrained"])


def main(encoder_factory=build_encoder) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f1_baseline.yaml"))
    ap.add_argument("--max-images", type=int, default=None, help="prueba rápida")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    k = cfg["k"]
    inp = prepare_inputs(cfg, args.max_images)
    out_dir = Path(cfg["out_dir"])

    summary = {}
    for spec in cfg["encoders"]:
        enc = encoder_factory(spec)
        gallery, query_sets = build_query_sets(enc, inp, cfg)
        index = GlobalIndex(make_client(cfg["qdrant_url"]), collection_name(enc.name, "fp32"), enc.dim)
        index.recreate()
        index.upsert(list(range(len(inp.ids))), gallery,
                     [{"file": n, "image_id": i} for n, i in zip(inp.names, inp.ids)])
        metrics = evaluate_query_sets(index, gallery, query_sets, k)
        write_run(out_dir, f"f1_{enc.name}", cfg, cfg["seed"], metrics,
                  {"encoder": spec, "n_gallery": len(inp.ids), "n_captions": len(inp.cap_texts)})
        summary[enc.name] = {"dim": enc.dim, "metrics": metrics}
        print(json.dumps({enc.name: metrics}, indent=2))

    dim = next(iter(summary.values()))["dim"]
    storage = measure_storage(inp.paths, dim, n_sample=cfg["storage_sample"], seed=cfg["seed"])
    write_run(out_dir, "f1_storage", cfg, cfg["seed"], storage)
    (out_dir / "f1_summary.json").write_text(
        json.dumps({"encoders": summary, "storage": storage}, indent=2))


if __name__ == "__main__":
    main()
