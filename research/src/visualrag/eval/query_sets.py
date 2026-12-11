"""Construcción compartida de galería y conjuntos de consultas (Fases 1, 2, 4 y 5)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.coco_meta import image_id_from_name, load_captions, load_categories, resolve_image_path
from ..data.relevance import category_qrels, text_qrels, transform_qrels
from ..data.transforms import TRANSFORMS
from .search_eval import QuerySet


def cached(path: Path, fn) -> np.ndarray:
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def load_split(cfg: dict, split: str, max_images: int | None = None) -> tuple[list[str], list[Path]]:
    with open(cfg["splits_csv"]) as f:
        names = sorted(r["file"] for r in csv.DictReader(f) if r["split"] == split)
    if max_images:
        names = names[:max_images]
    root = Path(cfg["coco_root"])
    return names, [resolve_image_path(root, n) for n in names]


@dataclass
class Inputs:
    names: list[str]
    paths: list[Path]
    ids: list[int]
    cap_texts: list[str]
    cap_pos: list[int]
    q_pos: list[int]
    cat_sets: list[set[int]]


def prepare_inputs(cfg: dict, max_images: int | None = None) -> Inputs:
    names, paths = load_split(cfg, cfg["split"], max_images)
    root = Path(cfg["coco_root"])
    ids = [image_id_from_name(n) for n in names]
    captions, categories = load_captions(root), load_categories(root)
    cap_texts, cap_pos = [], []
    for p, i in enumerate(ids):
        for c in captions.get(i, []):
            cap_texts.append(c)
            cap_pos.append(p)
    rng = np.random.default_rng(cfg["seed"])
    n_q = min(cfg["n_image_queries"], len(ids))
    q_pos = sorted(int(x) for x in rng.choice(len(ids), n_q, replace=False))
    return Inputs(names, paths, ids, cap_texts, cap_pos, q_pos, [categories.get(i, set()) for i in ids])


def build_query_sets(enc, inp: Inputs, cfg: dict) -> tuple[np.ndarray, list[QuerySet]]:
    cache_dir = Path(cfg["cache_dir"])
    tag = f"{enc.name}_{len(inp.ids)}"
    gallery = cached(cache_dir / f"{tag}_gallery.npy", lambda: enc.encode_paths(inp.paths))
    text_vecs = cached(cache_dir / f"{tag}_captions.npy", lambda: enc.encode_texts(inp.cap_texts))
    sets = [
        QuerySet("text2img", text_vecs, text_qrels(inp.cap_pos)),
        QuerySet("img2img_category", gallery[inp.q_pos],
                 category_qrels(inp.cat_sets, inp.q_pos, cfg["min_jaccard"]), exclude=inp.q_pos),
    ]
    for tname, fn in TRANSFORMS.items():
        def embed(fn=fn):
            imgs = []
            for p in inp.q_pos:
                with Image.open(inp.paths[p]) as im:
                    imgs.append(fn(im.convert("RGB")))
            return enc.encode_images(imgs)
        vecs = cached(cache_dir / f"{tag}_q_{tname}.npy", embed)
        sets.append(QuerySet(f"img2img_{tname}", vecs, transform_qrels(inp.q_pos)))
    return gallery, sets
