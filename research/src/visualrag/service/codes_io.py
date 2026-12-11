"""Empaquetado de códigos en bits: el archivo en disco ocupa lo que dice la contabilidad de bytes."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def bits_per_column(ks: Sequence[int]) -> list[int]:
    return [max(1, math.ceil(math.log2(k))) for k in ks]


def packed_size(n_patches: int, ks: Sequence[int]) -> int:
    return math.ceil(n_patches * sum(bits_per_column(ks)) / 8)


def pack_codes(codes: np.ndarray, ks: Sequence[int]) -> bytes:
    """codes (P, C) enteros → bytes. Cada columna j usa ceil(log2 ks[j]) bits, parche por parche."""
    bits = bits_per_column(ks)
    P, C = codes.shape
    if C != len(bits):
        raise ValueError("columnas y ks no coinciden")
    out = []
    for j, b in enumerate(bits):
        col = codes[:, j].astype(np.uint32)
        if col.max(initial=0) >= (1 << b):
            raise ValueError("código fuera de rango")
        shifts = np.arange(b - 1, -1, -1, dtype=np.uint32)
        out.append(((col[:, None] >> shifts[None]) & 1).astype(np.uint8))  # (P, b)
    stream = np.concatenate(out, axis=1).reshape(-1)  # parche a parche: [col0 bits, col1 bits, ...]
    return np.packbits(stream).tobytes()


def unpack_codes(data: bytes, n_patches: int, ks: Sequence[int]) -> np.ndarray:
    bits = bits_per_column(ks)
    total = n_patches * sum(bits)
    stream = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:total].reshape(n_patches, sum(bits))
    cols, off = [], 0
    for b in bits:
        chunk = stream[:, off : off + b].astype(np.uint32)
        cols.append((chunk << np.arange(b - 1, -1, -1, dtype=np.uint32)[None]).sum(1))
        off += b
    return np.stack(cols, axis=1).astype(np.int64)
