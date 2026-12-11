"""Fase 4: contabilidad de bytes, búsqueda sobre códigos y veredictos H2/H3."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .metrics import aggregate
from .search_eval import QuerySet, exact_search


def code_bytes_per_image(bits_per_patch: float, n_patches: int) -> int:
    return math.ceil(bits_per_patch * n_patches / 8)


def total_bytes_per_image(bits_per_patch: float, n_patches: int, shared_bytes: int, n_gallery: int,
                          extra_shared_bytes: int = 0) -> dict:
    """Códigos + (codebooks + mapa a CLIP + decoder) amortizados sobre la galería. Sin índice
    separado: la búsqueda se hace sobre los vectores reconstruidos desde los códigos."""
    codes = code_bytes_per_image(bits_per_patch, n_patches)
    amort = (shared_bytes + extra_shared_bytes) / max(n_gallery, 1)
    return {"code_bytes": codes, "shared_amortized": amort, "total": codes + amort}


class RidgeMap:
    """Regresión ridge de features pooleadas decodificadas (D) → embedding global CLIP (E)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.w: np.ndarray | None = None
        self.mu_x: np.ndarray | None = None
        self.mu_y: np.ndarray | None = None

    @property
    def shared_bytes(self) -> int:
        return (self.w.size + self.mu_x.size + self.mu_y.size) * 2  # FP16

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.mu_x, self.mu_y = x.mean(0), y.mean(0)
        xc, yc = x - self.mu_x, y - self.mu_y
        a = xc.T @ xc + self.alpha * len(x) * np.eye(x.shape[1], dtype=np.float64)
        self.w = np.linalg.solve(a, xc.T @ yc).astype(np.float32)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.mu_x) @ self.w + self.mu_y
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)


def pool_patches(patches: np.ndarray) -> np.ndarray:
    """(n, P, D) → (n, D) por promedio."""
    return patches.astype(np.float32).mean(axis=1)


def feature_error(orig: np.ndarray, dec: np.ndarray) -> dict:
    """Error relativo en espacio de features: MSE / varianza total y similitud coseno media."""
    o, d = orig.astype(np.float32), dec.astype(np.float32)
    mse = float(((o - d) ** 2).sum(1).mean() / max(float(((o - o.mean(0)) ** 2).sum(1).mean()), 1e-12))
    cos = float(((o * d).sum(1) / (np.linalg.norm(o, axis=1) * np.linalg.norm(d, axis=1) + 1e-12)).mean())
    return {"rel_mse": mse, "cosine": cos}


def search_from_codes(gallery_vecs: np.ndarray, query_sets: Sequence[QuerySet], k: int = 10) -> dict:
    return {qs.name: aggregate(exact_search(gallery_vecs, qs.vectors, k, qs.exclude), qs.qrels, k)
            for qs in query_sets}


def h2_verdict(method_points: list[dict], jpeg_curve: list[dict]) -> dict:
    """H2: la reconstrucción desde códigos no es sistemáticamente peor que JPEG/WebP al mismo
    tamaño. `method_points`: {method, bytes, ssim, lpips?}; `jpeg_curve`: ídem para el códec
    convencional (se interpola en bytes). Peor = SSIM menor o LPIPS mayor."""
    xs = [p["bytes"] for p in sorted(jpeg_curve, key=lambda p: p["bytes"])]
    ssim_ref = [p["ssim"] for p in sorted(jpeg_curve, key=lambda p: p["bytes"])]
    has_lpips = all("lpips" in p for p in jpeg_curve)
    lp_ref = [p["lpips"] for p in sorted(jpeg_curve, key=lambda p: p["bytes"])] if has_lpips else None
    rows, comparable = [], 0
    for p in method_points:
        if not (xs[0] <= p["bytes"] <= xs[-1]):
            continue
        comparable += 1
        s_ref = float(np.interp(p["bytes"], xs, ssim_ref))
        better_ssim = p["ssim"] >= s_ref
        better_lp = True
        if has_lpips and "lpips" in p:
            better_lp = p["lpips"] <= float(np.interp(p["bytes"], xs, lp_ref))
        rows.append({"method": p["method"], "bytes": p["bytes"], "ssim_vs_ref": [p["ssim"], s_ref],
                     "not_worse": bool(better_ssim and better_lp)})
    return {"comparable_points": comparable, "points": rows,
            "supported": bool(rows) and all(r["not_worse"] for r in rows),
            "note": "Solo cuenta puntos dentro del rango de bytes de la curva de referencia."}


def h3_verdict(shared: dict, baseline: dict, min_rel_recall: float = 0.95,
               primary: Sequence[str] = ("text2img", "img2img_jpeg50"), k: int = 10) -> dict:
    """H3 respaldada si bytes totales < baseline separado, recall relativo >= 95 % en los
    conjuntos primarios y calidad de reconstrucción no peor que la referencia (campo opcional)."""
    def ratio(a, b):  # baseline sin señal (recall 0) => no comparable => no cuenta como respaldo
        return a / b if b > 0 else float("nan")

    rel = {s: ratio(shared["metrics"][s][f"recall@{k}"], baseline["metrics"][s][f"recall@{k}"]) for s in primary}
    fewer = shared["total_bytes"] < baseline["total_bytes"]
    recall_ok = all(v >= min_rel_recall for v in rel.values())  # NaN >= x es False
    recon_ok = shared.get("recon_not_worse", None)
    return {"fewer_bytes": fewer, "bytes_ratio": baseline["total_bytes"] / shared["total_bytes"],
            "rel_recall": rel, "recall_ok": recall_ok, "recon_not_worse": recon_ok,
            "supported": bool(fewer and recall_ok and recon_ok is True),
            "pending_reconstruction": recon_ok is None}
