"""Fase 5: búsqueda por regiones sobre códigos y veredicto de H4."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from PIL import Image

from .search_eval import QuerySet

MIN_AREA = 0.02  # área mínima de una instancia (docs/relevancia.md)


def build_region_queries(enc, paths: Sequence, ids: Sequence[int], boxes_db: dict, n_queries: int,
                         seed: int) -> QuerySet:
    """Consulta = recorte de un bbox con área >= 2 %. Relevantes = otras imágenes de la galería con
    una instancia de la misma categoría y área >= 2 %. La imagen de origen se excluye."""
    has_cat: dict[int, set[int]] = defaultdict(set)
    cands = []
    for pos, i in enumerate(ids):
        info = boxes_db.get(i)
        if not info or not info["w"]:
            continue
        for cat, x, y, w, h in info["boxes"]:
            if w * h / (info["w"] * info["h"]) >= MIN_AREA:
                has_cat[cat].add(pos)
                cands.append((pos, cat, x, y, w, h))
    if not cands:
        raise ValueError("no hay instancias con área suficiente")
    rng = np.random.default_rng(seed)
    pick = [cands[j] for j in sorted(rng.choice(len(cands), min(n_queries, len(cands)), replace=False))]
    crops, qrels, excl = [], [], []
    for pos, cat, x, y, w, h in pick:
        with Image.open(paths[pos]) as im:
            sx, sy = im.width / boxes_db[ids[pos]]["w"], im.height / boxes_db[ids[pos]]["h"]
            crops.append(im.convert("RGB").crop((int(x * sx), int(y * sy), int((x + w) * sx) + 1, int((y + h) * sy) + 1)))
        qrels.append({p: 1.0 for p in has_cat[cat] if p != pos})
        excl.append(pos)
    return QuerySet("region2img", enc.encode_images(crops), qrels, exclude=excl)


def window_pool(decoded: np.ndarray, grid: tuple[int, int], win: int, stride: int) -> np.ndarray:
    """(n, P, D) → (n, W, D): promedio de las features decodificadas por ventana de parches."""
    n, P, D = decoded.shape
    g = decoded.reshape(n, grid[0], grid[1], D)
    out = []
    for r in range(0, grid[0] - win + 1, stride):
        for c in range(0, grid[1] - win + 1, stride):
            out.append(g[:, r : r + win, c : c + win].mean(axis=(1, 2)))
    return np.stack(out, axis=1)


def window_max_search(queries: np.ndarray, window_vecs: np.ndarray, k: int,
                      exclude: Sequence[int | None] | None = None) -> list[list[int]]:
    """window_vecs (n, W, E) normalizados. Puntaje de una imagen = máximo coseno sobre sus ventanas."""
    n, W, E = window_vecs.shape
    flat = window_vecs.reshape(-1, E)
    out = []
    for qi, q in enumerate(queries):
        s = (flat @ q).reshape(n, W).max(axis=1)
        if exclude is not None and exclude[qi] is not None:
            s[exclude[qi]] = -np.inf
        top = np.argpartition(-s, min(k, n - 1))[:k]
        out.append([int(i) for i in top[np.argsort(-s[top])]])
    return out


def h4_verdict(adaptive_by_seed: dict[str, list[float]], uniform_by_seed: dict[str, list[float]]) -> dict:
    """H4: mejora consistente frente a compresión uniforme *al mismo tamaño* en todas las semillas.

    Ambos dicts: nombre de variante → lista (una entrada por semilla) de la métrica primaria; el
    uniforme ya viene interpolado al tamaño del adaptativo. Respaldada si en TODAS las semillas la
    ganancia es positiva y la ganancia media supera la dispersión entre semillas del adaptativo."""
    out = {}
    for name, a in adaptive_by_seed.items():
        u = uniform_by_seed[name]
        gain = np.array(a) - np.array(u)
        std = float(np.std(a)) if len(a) > 1 else 0.0
        out[name] = {"gain_per_seed": gain.tolist(), "mean_gain": float(gain.mean()), "seed_std": std,
                     "supported": bool((gain > 0).all() and gain.mean() > std)}
    return out
