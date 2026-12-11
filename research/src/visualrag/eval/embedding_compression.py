"""Fase 2: evalúa cuantizadores de embeddings frente al baseline FP32 (H1)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..quantization.embeddings import Quantizer
from .metrics import aggregate
from .search_eval import QuerySet, exact_search

PRIMARY_SETS = ("text2img", "img2img_jpeg50")  # métricas que definen el veredicto de H1


def rerank_search(gallery_fp32: np.ndarray, decoded: np.ndarray, queries: np.ndarray, k: int,
                  shortlist: int, exclude: Sequence[int | None] | None) -> list[list[int]]:
    """Preselecciona `shortlist` candidatos con los vectores comprimidos y reordena con los FP32.

    Ojo: requiere conservar los FP32 originales, por lo que NO reduce el almacenamiento total;
    sirve para medir cuánta calidad se puede recuperar (F2-T3).
    """
    cand = exact_search(decoded, queries, shortlist, exclude)
    out = []
    for qi, c in enumerate(cand):
        scores = gallery_fp32[c] @ queries[qi]
        out.append([c[i] for i in np.argsort(-scores)[:k]])
    return out


def evaluate_quantizer(q: Quantizer, gallery: np.ndarray, train: np.ndarray,
                       query_sets: Sequence[QuerySet], k: int = 10,
                       rerank_shortlist: int | None = None) -> dict:
    """Devuelve métricas por conjunto de consultas y la contabilidad de bytes.

    La búsqueda se hace sobre los vectores decodificados con la consulta exacta, lo que equivale
    a distancia asimétrica (ADC) para producto interno.
    """
    q.fit(train)
    decoded = q.decode(q.encode(gallery))
    res: dict = {"bytes_per_vector": q.bytes_per_vector, "shared_bytes": q.shared_bytes,
                 "total_bytes_per_vector": q.total_bytes_per_vector(len(gallery)), "sets": {}}
    for qs in query_sets:
        ranked = (rerank_search(gallery, decoded, qs.vectors, k, rerank_shortlist, qs.exclude)
                  if rerank_shortlist else exact_search(decoded, qs.vectors, k, qs.exclude))
        res["sets"][qs.name] = aggregate(ranked, qs.qrels, k)
    return res


def _ratio(a: float, b: float) -> float:
    """a/b; NaN si el baseline es 0 (conjunto sin señal: no permite comparar)."""
    return a / b if b > 0 else float("nan")


def relative_to_baseline(results: dict[str, dict], baseline: str = "fp32", k: int = 10) -> None:
    """Agrega `rel_recall`, `rel_ndcg` y `compression` (vs baseline) in-place."""
    base = results[baseline]
    for r in results.values():
        r["compression"] = base["total_bytes_per_vector"] / r["total_bytes_per_vector"]
        r["rel"] = {
            name: {
                "recall": _ratio(m[f"recall@{k}"], base["sets"][name][f"recall@{k}"]),
                "ndcg": _ratio(m[f"ndcg@{k}"], base["sets"][name][f"ndcg@{k}"]),
            }
            for name, m in r["sets"].items()
        }


def h1_verdict(results: dict[str, dict], min_ratio: float = 8.0, min_rel_recall: float = 0.95,
               primary: Sequence[str] = PRIMARY_SETS) -> dict:
    """H1 respaldada si algún método sin re-ranking logra >= min_ratio de compresión del embedding
    con recall relativo >= min_rel_recall en todos los conjuntos primarios."""
    ok, best = [], None
    for name, r in results.items():
        if name.endswith("+rerank"):
            continue
        sets = [s for s in primary if s in r["rel"]]
        vals = [r["rel"][s]["recall"] for s in sets]
        worst = float("nan") if any(np.isnan(v) for v in vals) else min(vals)
        if r["compression"] >= min_ratio and worst >= min_rel_recall:
            ok.append(name)
        if r["compression"] >= min_ratio and not np.isnan(worst) and (best is None or worst > best[1]):
            best = (name, worst)
    return {"supported": bool(ok), "methods_meeting_criteria": ok,
            "best_at_min_ratio": None if best is None else {"method": best[0], "worst_rel_recall": best[1]},
            "criteria": {"min_ratio": min_ratio, "min_rel_recall": min_rel_recall,
                         "primary_sets": list(primary)}}
