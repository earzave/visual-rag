"""Cuantizadores de embeddings globales (Fase 2): FP32, FP16, INT8 por dimensión y PQ (FAISS).

Contabilidad de bytes: `bytes_per_vector` es lo que se guarda por imagen; `shared_bytes` es el
costo fijo (escalas, codebook PQ) que se amortiza entre las N imágenes de la galería.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class Quantizer:
    name: str
    bytes_per_vector: float
    shared_bytes: int = 0

    def fit(self, train: np.ndarray) -> "Quantizer":
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def decode(self, codes: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def total_bytes_per_vector(self, n_gallery: int) -> float:
        return self.bytes_per_vector + self.shared_bytes / max(n_gallery, 1)


@dataclass
class Fp32(Quantizer):
    dim: int
    name: str = "fp32"

    def __post_init__(self):
        self.bytes_per_vector = self.dim * 4
        self.shared_bytes = 0

    def encode(self, x):
        return x.astype(np.float32)

    def decode(self, codes):
        return codes.astype(np.float32)


@dataclass
class Fp16(Quantizer):
    dim: int
    name: str = "fp16"

    def __post_init__(self):
        self.bytes_per_vector = self.dim * 2
        self.shared_bytes = 0

    def encode(self, x):
        return x.astype(np.float16)

    def decode(self, codes):
        return codes.astype(np.float32)


@dataclass
class Int8(Quantizer):
    """INT8 afín por dimensión: min/escala ajustados sobre el set de entrenamiento."""
    dim: int
    name: str = "int8"

    def __post_init__(self):
        self.bytes_per_vector = self.dim
        self.shared_bytes = self.dim * 4 * 2  # min y escala en FP32
        self.lo = np.zeros(self.dim, np.float32)
        self.scale = np.ones(self.dim, np.float32)

    def fit(self, train):
        self.lo = train.min(axis=0).astype(np.float32)
        hi = train.max(axis=0).astype(np.float32)
        self.scale = np.maximum(hi - self.lo, 1e-8) / 255.0
        return self

    def encode(self, x):
        return np.clip(np.rint((x - self.lo) / self.scale), 0, 255).astype(np.uint8)

    def decode(self, codes):
        return codes.astype(np.float32) * self.scale + self.lo


class PQ(Quantizer):
    """Product Quantization con faiss.ProductQuantizer (m subvectores, nbits por subvector)."""

    def __init__(self, dim: int, m: int, nbits: int = 8, seed: int = 0):
        import faiss
        if dim % m:
            raise ValueError("dim debe ser múltiplo de m")
        self.dim, self.m, self.nbits, self.seed = dim, m, nbits, seed
        self.pq = faiss.ProductQuantizer(dim, m, nbits)
        self.pq.cp.seed = seed
        self.name = f"pq_m{m}_b{nbits}"
        self.bytes_per_vector = float(self.pq.code_size)
        # codebook: m * 2^nbits * (dim/m) floats FP32
        self.shared_bytes = m * (2**nbits) * (dim // m) * 4

    def fit(self, train):
        self.pq.train(np.ascontiguousarray(train, dtype=np.float32))
        return self

    def encode(self, x):
        return self.pq.compute_codes(np.ascontiguousarray(x, dtype=np.float32))

    def decode(self, codes):
        return self.pq.decode(codes)


def build(spec: dict, dim: int, seed: int = 0) -> Quantizer:
    kind = spec["method"]
    if kind == "fp32":
        return Fp32(dim)
    if kind == "fp16":
        return Fp16(dim)
    if kind == "int8":
        return Int8(dim)
    if kind == "pq":
        return PQ(dim, spec["m"], spec.get("nbits", 8), seed)
    raise ValueError(kind)
