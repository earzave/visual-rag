"""Fase 5: asignación adaptativa de niveles RVQ por parche según un mapa de relevancia."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .codebooks import RVQ


def allocate_levels(scores: np.ndarray, fractions: Sequence[float]) -> np.ndarray:
    """scores (n, P) → niveles (n, P) en {1..L}. `fractions[i]` es la fracción de parches de cada
    imagen que recibe i+1 niveles; los más relevantes reciben más. Mismo presupuesto en todas las
    imágenes (el tamaño por imagen es constante, lo que simplifica la comparación)."""
    fr = np.asarray(fractions, dtype=np.float64)
    if abs(fr.sum() - 1.0) > 1e-6:
        raise ValueError("las fracciones deben sumar 1")
    n, P = scores.shape
    counts = np.floor(fr * P).astype(int)
    counts[-1] += P - counts.sum()  # el resto va al nivel más alto
    levels = np.empty((n, P), dtype=np.int64)
    order = np.argsort(-scores, axis=1)  # más relevante primero
    # los primeros counts[-1] parches (más relevantes) → L niveles, y así hacia abajo
    bounds = np.cumsum(counts[::-1])
    lvl_for_rank = np.empty(P, dtype=np.int64)
    start = 0
    for lvl, end in zip(range(len(fr), 0, -1), bounds):
        lvl_for_rank[start:end] = lvl
        start = end
    for i in range(n):
        levels[i, order[i]] = lvl_for_rank
    return levels


def decode_with_levels(rvq: RVQ, codes: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """codes (N, L) completos; levels (N,) → features decodificadas usando solo los primeros
    `levels[i]` niveles de cada parche."""
    N, L = codes.shape
    D = rvq.books[0].shape[1]
    out = np.zeros((N, D), dtype=np.float32)
    for lvl in range(L):
        m = levels > lvl
        if m.any():
            out[m] += rvq.books[lvl][codes[m, lvl]]
    return out


def bits_for_levels(rvq: RVQ, levels: np.ndarray) -> float:
    """Bits medios por parche de los códigos (sin la información lateral)."""
    cum = np.concatenate([[0.0], np.cumsum([math.log2(k) for k in rvq.ks])])
    return float(cum[levels].mean())


def side_info_bits(n_levels: int, levels: np.ndarray | None = None) -> dict:
    """Costo por parche de transmitir el mapa de niveles: longitud fija y entropía empírica."""
    fixed = math.ceil(math.log2(n_levels)) if n_levels > 1 else 0
    ent = None
    if levels is not None:
        p = np.bincount(levels.ravel(), minlength=n_levels + 1)[1:].astype(np.float64)
        p = p[p > 0] / p.sum()
        ent = float(-(p * np.log2(p)).sum())
    return {"fixed": fixed, "entropy": ent}
