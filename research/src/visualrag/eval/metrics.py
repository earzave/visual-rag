"""Métricas de recuperación con relevancia graduada.

Cada consulta tiene un qrel: dict {posición_en_galería: ganancia > 0}. La ganancia es lineal
(no 2^g - 1), documentado en docs/relevancia.md. Una consulta sin relevantes se descarta y se cuenta.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def query_metrics(ranked: Sequence[int], rel: dict[int, float], k: int = 10) -> dict[str, float]:
    top = list(ranked[:k])
    relevant = {i for i, g in rel.items() if g > 0}
    hits = [i for i in top if i in relevant]
    rr = next((1.0 / (r + 1) for r, i in enumerate(top) if i in relevant), 0.0)
    ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
    ndcg = _dcg([rel.get(i, 0.0) for i in top]) / _dcg(ideal)
    return {
        f"recall@{k}": len(hits) / len(relevant),
        f"recall_capped@{k}": len(hits) / min(len(relevant), k),
        f"hit@{k}": 1.0 if hits else 0.0,
        f"precision@{k}": len(hits) / k,
        f"mrr@{k}": rr,
        f"ndcg@{k}": ndcg,
    }


def aggregate(
    rankings: Sequence[Sequence[int]], qrels: Sequence[dict[int, float]], k: int = 10
) -> dict[str, float]:
    rows = [query_metrics(r, q, k) for r, q in zip(rankings, qrels) if any(g > 0 for g in q.values())]
    if not rows:
        raise ValueError("ninguna consulta tiene documentos relevantes")
    out = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
    out["n_queries"] = len(rows)
    out["n_skipped"] = len(rankings) - len(rows)
    return out


def latency_summary(latencies_s: Sequence[float]) -> dict[str, float]:
    a = np.asarray(latencies_s) * 1000.0
    return {"latency_p50_ms": float(np.percentile(a, 50)), "latency_p95_ms": float(np.percentile(a, 95))}
