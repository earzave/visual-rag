"""Codebooks para features locales (Fase 4): VQ (k-means), RVQ y jerárquico semántica→textura.

Todo en NumPy/FAISS (sin torch). Las features se esperan como arrays (N, D) float32.
Contabilidad: `bits_per_patch` (longitud fija) y `shared_bytes` (codebooks en FP16).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

FP16 = 2  # bytes por valor al guardar codebooks


def _kmeans(x: np.ndarray, k: int, seed: int, niter: int = 20) -> np.ndarray:
    import faiss
    x = np.ascontiguousarray(x, dtype=np.float32)
    k = max(1, min(k, len(x)))
    km = faiss.Kmeans(x.shape[1], k, niter=niter, seed=seed, verbose=False, max_points_per_centroid=256)
    km.train(x)
    return km.centroids.copy()


def nearest(x: np.ndarray, centroids: np.ndarray, block: int = 65536) -> np.ndarray:
    """Índice del centroide L2 más cercano (por bloques)."""
    c2 = (centroids**2).sum(1)
    out = np.empty(len(x), dtype=np.int64)
    for s in range(0, len(x), block):
        xb = x[s : s + block].astype(np.float32)
        out[s : s + block] = np.argmin(c2[None] - 2.0 * xb @ centroids.T, axis=1)
    return out


class VQ:
    def __init__(self, k: int, seed: int = 0, niter: int = 20):
        self.k, self.seed, self.niter = k, seed, niter
        self.name = f"vq_k{k}"
        self.centroids: np.ndarray | None = None

    @property
    def bits_per_patch(self) -> float:
        return math.log2(self.k)

    @property
    def shared_bytes(self) -> int:
        return self.centroids.size * FP16

    def fit(self, x: np.ndarray):
        self.centroids = _kmeans(x, self.k, self.seed, self.niter)
        self.k = len(self.centroids)
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        return nearest(x, self.centroids)[:, None]  # (N, 1)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return self.centroids[codes[:, 0]]


class RVQ:
    """Cuantización residual: cada nivel cuantiza el residuo del anterior."""

    def __init__(self, ks: Sequence[int], seed: int = 0, niter: int = 20):
        self.ks, self.seed, self.niter = list(ks), seed, niter
        self.name = "rvq_" + "x".join(map(str, self.ks))
        self.books: list[np.ndarray] = []

    @property
    def bits_per_patch(self) -> float:
        return sum(math.log2(k) for k in self.ks)

    @property
    def shared_bytes(self) -> int:
        return sum(b.size for b in self.books) * FP16

    def fit(self, x: np.ndarray):
        res = x.astype(np.float32).copy()
        self.books = []
        for lvl, k in enumerate(self.ks):
            cb = _kmeans(res, k, self.seed + lvl, self.niter)
            self.books.append(cb)
            res -= cb[nearest(res, cb)]
        return self

    def encode(self, x: np.ndarray, levels: int | None = None) -> np.ndarray:
        res = x.astype(np.float32).copy()
        codes = []
        for cb in self.books[: levels or len(self.books)]:
            idx = nearest(res, cb)
            codes.append(idx)
            res -= cb[idx]
        return np.stack(codes, axis=1)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        out = np.zeros((len(codes), self.books[0].shape[1]), dtype=np.float32)
        for lvl in range(codes.shape[1]):
            out += self.books[lvl][codes[:, lvl]]
        return out


class Hierarchical:
    """Semántica→textura (estilo SemHiTok): un codebook semántico y un subcodebook de textura por
    cada código semántico. `sem` y `tex` son dos vistas de los mismos parches (misma N)."""

    def __init__(self, k_sem: int, k_tex: int, seed: int = 0, niter: int = 20):
        self.k_sem, self.k_tex, self.seed, self.niter = k_sem, k_tex, seed, niter
        self.name = f"hier_s{k_sem}_t{k_tex}"
        self.sem_book: np.ndarray | None = None
        self.tex_books: np.ndarray | None = None  # (k_sem, k_tex, D_tex)

    @property
    def bits_per_patch(self) -> float:
        return math.log2(self.k_sem) + math.log2(self.k_tex)

    @property
    def shared_bytes(self) -> int:
        return (self.sem_book.size + self.tex_books.size) * FP16

    def fit(self, sem: np.ndarray, tex: np.ndarray):
        self.sem_book = _kmeans(sem, self.k_sem, self.seed, self.niter)
        self.k_sem = len(self.sem_book)
        assign = nearest(sem, self.sem_book)
        d = tex.shape[1]
        books = np.zeros((self.k_sem, self.k_tex, d), dtype=np.float32)
        for c in range(self.k_sem):
            pts = tex[assign == c]
            if len(pts) == 0:
                books[c] = tex.mean(0)
                continue
            cb = _kmeans(pts, self.k_tex, self.seed + 1 + c, self.niter)
            if len(cb) < self.k_tex:  # celdas chicas: se rellena repitiendo el primer centroide
                cb = np.concatenate([cb, np.repeat(cb[:1], self.k_tex - len(cb), axis=0)])
            books[c] = cb
        self.tex_books = books
        return self

    def encode(self, sem: np.ndarray, tex: np.ndarray) -> np.ndarray:
        s = nearest(sem, self.sem_book)
        t = np.zeros(len(tex), dtype=np.int64)
        for c in np.unique(s):
            m = s == c
            t[m] = nearest(tex[m], self.tex_books[c])
        return np.stack([s, t], axis=1)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Devuelve la feature de textura decodificada (espacio `tex`)."""
        return self.tex_books[codes[:, 0], codes[:, 1]]

    def decode_semantic(self, codes: np.ndarray) -> np.ndarray:
        return self.sem_book[codes[:, 0]]


def entropy_bits_per_patch(codes: np.ndarray, ks: Sequence[int]) -> float:
    """Entropía empírica (bits/parche) de cada columna de códigos; cota de un codificador ideal."""
    total = 0.0
    for j, k in enumerate(ks):
        p = np.bincount(codes[:, j], minlength=k).astype(np.float64)
        p = p[p > 0] / p.sum()
        total += float(-(p * np.log2(p)).sum())
    return total


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def fit_method(spec: dict, train: np.ndarray, seed: int):
    """Entrena el método descrito por `spec` y devuelve (modelo, encode_decode, ks).

    encode_decode(x) -> (codes (N, ncols), decoded (N, D)). Para `hier`, la vista semántica es
    la feature normalizada (coseno) y la de textura es la feature cruda; reemplazar `sem` por
    features alineadas con CLIP a nivel de parche es una extensión pendiente (ADR 0004).
    """
    kind = spec["method"]
    train = train.astype(np.float32)
    if kind == "vq":
        m = VQ(spec["k"], seed).fit(train)
        def ed(x):
            c = m.encode(x)
            return c, m.decode(c)
        return m, ed, [m.k]
    if kind == "rvq":
        m = RVQ(spec["ks"], seed).fit(train)
        def ed(x):
            c = m.encode(x)
            return c, m.decode(c)
        return m, ed, list(m.ks)
    if kind == "hier":
        m = Hierarchical(spec["k_sem"], spec["k_tex"], seed).fit(l2norm(train), train)
        def ed(x):
            c = m.encode(l2norm(x), x)
            return c, m.decode(c)
        return m, ed, [m.k_sem, m.k_tex]
    raise ValueError(kind)


def adapter(model):
    """(encode, decode) separados para un modelo ya entrenado (lo que necesita el servicio)."""
    if isinstance(model, Hierarchical):
        return (lambda x: model.encode(l2norm(x.astype(np.float32)), x.astype(np.float32))), model.decode
    return (lambda x: model.encode(x.astype(np.float32))), model.decode


def code_ks(model) -> list[int]:
    if isinstance(model, VQ):
        return [model.k]
    if isinstance(model, RVQ):
        return list(model.ks)
    return [model.k_sem, model.k_tex]


def save_model(model, path) -> None:
    if isinstance(model, VQ):
        np.savez(path, kind="vq", c=model.centroids)
    elif isinstance(model, RVQ):
        np.savez(path, kind="rvq", ks=np.array(model.ks), **{f"b{i}": b for i, b in enumerate(model.books)})
    else:
        np.savez(path, kind="hier", sem=model.sem_book, tex=model.tex_books)


def load_model(path):
    z = np.load(path, allow_pickle=False)
    kind = str(z["kind"])
    if kind == "vq":
        m = VQ(len(z["c"]))
        m.centroids = z["c"]
    elif kind == "rvq":
        m = RVQ([int(k) for k in z["ks"]])
        m.books = [z[f"b{i}"] for i in range(len(m.ks))]
    else:
        m = Hierarchical(len(z["sem"]), z["tex"].shape[1])
        m.sem_book, m.tex_books = z["sem"], z["tex"]
    return m
