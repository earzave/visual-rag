"""Fase 1: baseline de búsqueda (F1-T2..T5).

Para cada encoder configurado: embebe la galería de prueba, arma las consultas
(texto→imagen, imagen→imagen por categorías y por transformaciones), indexa en Qdrant,
evalúa y guarda results/f1/f1_<encoder>.json. Mide además el almacenamiento (F1-T5).

Uso: python experiments/f1_baseline.py --config configs/f1_baseline.yaml [--max-images 500]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from visualrag.data.coco_meta import (image_id_from_name, load_captions, load_categories,
                                      resolve_image_path)
from visualrag.data.relevance import category_qrels, text_qrels, transform_qrels
from visualrag.data.transforms import TRANSFORMS
from visualrag.eval.search_eval import QuerySet, evaluate_query_sets
from visualrag.eval.storage import measure_storage
from visualrag.index.qdrant_index import GlobalIndex, collection_name, make_client
from visualrag.tracking import write_run


def load_gallery(cfg: dict, max_images: int | None) -> tuple[list[str], list[Path]]:
    with open(cfg["splits_csv"]) as f:
        names = [r["file"] for r in csv.DictReader(f) if r["split"] == cfg["split"]]
    names.sort()
    if max_images:
        names = names[:max_images]
    root = Path(cfg["coco_root"])
    return names, [resolve_image_path(root, n) for n in names]


def build_encoder(spec: dict):
    from visualrag.encoders.openclip import OpenClipEncoder
    return OpenClipEncoder(spec["model_name"], spec["pretrained"])


def cached(path: Path, fn) -> np.ndarray:
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def main(encoder_factory=build_encoder) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f1_baseline.yaml"))
    ap.add_argument("--max-images", type=int, default=None, help="prueba rápida")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    rng = np.random.default_rng(cfg["seed"])
    k = cfg["k"]

    names, paths = load_gallery(cfg, args.max_images)
    root = Path(cfg["coco_root"])
    ids = [image_id_from_name(n) for n in names]
    captions = load_captions(root)
    categories = load_categories(root)
    out_dir = Path(cfg["out_dir"])
    cache_dir = Path(cfg["cache_dir"])

    cap_texts, cap_pos = [], []
    for p, i in enumerate(ids):
        for c in captions.get(i, []):
            cap_texts.append(c)
            cap_pos.append(p)

    n_q = min(cfg["n_image_queries"], len(ids))
    q_pos = sorted(int(x) for x in rng.choice(len(ids), n_q, replace=False))
    cat_sets = [categories.get(i, set()) for i in ids]

    summary = {}
    for spec in cfg["encoders"]:
        enc = encoder_factory(spec)
        tag = f"{enc.name}_{len(ids)}"
        gallery = cached(cache_dir / f"{tag}_gallery.npy", lambda: enc.encode_paths(paths))
        text_vecs = cached(cache_dir / f"{tag}_captions.npy", lambda: enc.encode_texts(cap_texts))
        query_sets = [
            QuerySet("text2img", text_vecs, text_qrels(cap_pos)),
            QuerySet("img2img_category", gallery[q_pos],
                     category_qrels(cat_sets, q_pos, cfg["min_jaccard"]), exclude=q_pos),
        ]
        for tname, fn in TRANSFORMS.items():
            def embed(fn=fn):
                imgs = []
                for p in q_pos:
                    with Image.open(paths[p]) as im:
                        imgs.append(fn(im.convert("RGB")))
                return enc.encode_images(imgs)
            vecs = cached(cache_dir / f"{tag}_q_{tname}.npy", embed)
            query_sets.append(QuerySet(f"img2img_{tname}", vecs, transform_qrels(q_pos)))

        index = GlobalIndex(make_client(cfg["qdrant_url"]), collection_name(enc.name, "fp32"), enc.dim)
        index.recreate()
        index.upsert(list(range(len(ids))), gallery,
                     [{"file": n, "image_id": i} for n, i in zip(names, ids)])
        metrics = evaluate_query_sets(index, gallery, query_sets, k)
        write_run(out_dir, f"f1_{enc.name}", cfg, cfg["seed"], metrics,
                  {"encoder": spec, "n_gallery": len(ids), "n_captions": len(cap_texts)})
        summary[enc.name] = {"dim": enc.dim, "metrics": metrics}
        print(json.dumps({enc.name: metrics}, indent=2))

    dim = next(iter(summary.values()))["dim"]
    storage = measure_storage(paths, dim, n_sample=cfg["storage_sample"], seed=cfg["seed"])
    write_run(out_dir, "f1_storage", cfg, cfg["seed"], storage)
    (out_dir / "f1_summary.json").write_text(
        json.dumps({"encoders": summary, "storage": storage}, indent=2))


if __name__ == "__main__":
    main()
