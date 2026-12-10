from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..index.qdrant_index import GlobalIndex
from .metrics import aggregate, latency_summary


@dataclass
class QuerySet:
    name: str
    vectors: np.ndarray
    qrels: list[dict[int, float]]
    exclude: list[int | None] | None = None  # posición a excluir del ranking (la propia consulta)


def exact_search(gallery: np.ndarray, queries: np.ndarray, k: int = 10,
                 exclude: Sequence[int | None] | None = None, block: int = 1024) -> list[list[int]]:
    """Búsqueda exacta por producto interno (vectores normalizados => coseno). Referencia sin índice."""
    out: list[list[int]] = []
    for s in range(0, len(queries), block):
        scores = queries[s : s + block] @ gallery.T
        if exclude is not None:
            for r in range(scores.shape[0]):
                e = exclude[s + r]
                if e is not None:
                    scores[r, e] = -np.inf
        top = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
        for r in range(scores.shape[0]):
            order = top[r][np.argsort(-scores[r, top[r]])]
            out.append([int(i) for i in order])
    return out


def evaluate_query_sets(index: GlobalIndex, gallery: np.ndarray, query_sets: Sequence[QuerySet],
                        k: int = 10) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for qs in query_sets:
        rankings, lat = index.search_many(qs.vectors, k, qs.exclude)
        m = aggregate(rankings, qs.qrels, k)
        m.update(latency_summary(lat))
        exact = aggregate(exact_search(gallery, qs.vectors, k, qs.exclude), qs.qrels, k)
        m[f"exact_ndcg@{k}"] = exact[f"ndcg@{k}"]
        m[f"exact_recall@{k}"] = exact[f"recall@{k}"]
        results[qs.name] = m
    return results
