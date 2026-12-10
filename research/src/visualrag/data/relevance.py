"""Construcción de qrels según docs/relevancia.md."""
from __future__ import annotations

import numpy as np


def text_qrels(caption_image_pos: list[int]) -> list[dict[int, float]]:
    """Texto→imagen: cada caption tiene exactamente una imagen relevante."""
    return [{p: 1.0} for p in caption_image_pos]


def transform_qrels(source_pos: list[int]) -> list[dict[int, float]]:
    """Imagen transformada→original: la original es la única relevante."""
    return [{p: 1.0} for p in source_pos]


def category_qrels(
    category_sets: list[set[int]],
    query_pos: list[int],
    min_jaccard: float = 0.5,
    block: int = 512,
) -> list[dict[int, float]]:
    """Imagen→imagen por categorías: ganancia = Jaccard de categorías COCO si >= min_jaccard.

    Se excluye la propia imagen consulta. Consultas sin categorías quedan con qrel vacío
    (las métricas las descartan).
    """
    cats = sorted({c for s in category_sets for c in s})
    col = {c: j for j, c in enumerate(cats)}
    m = np.zeros((len(category_sets), max(len(cats), 1)), dtype=np.float32)
    for i, s in enumerate(category_sets):
        for c in s:
            m[i, col[c]] = 1.0
    sizes = m.sum(axis=1)
    out: list[dict[int, float]] = []
    for start in range(0, len(query_pos), block):
        qp = np.asarray(query_pos[start : start + block])
        inter = m[qp] @ m.T
        union = sizes[qp][:, None] + sizes[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        jac[np.arange(len(qp)), qp] = 0.0  # excluye la propia consulta
        for row in jac:
            idx = np.nonzero(row >= min_jaccard)[0]
            out.append({int(i): float(row[i]) for i in idx})
    return out
