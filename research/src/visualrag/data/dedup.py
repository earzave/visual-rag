"""Detección de casi-duplicados con hash perceptual de 64 bits.

Usa multi-index hashing: se parte el hash en 4 bandas de 16 bits. Por el principio del
palomar, dos hashes con distancia de Hamming <= 3 coinciden exactamente en al menos una banda,
así que solo se comparan candidatos que comparten alguna banda. Los pares dentro del umbral
se unen con union-find y cada componente conexa es un grupo de duplicados.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

BANDS = 4
BAND_BITS = 16


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def duplicate_groups(hashes: list[int], max_distance: int = 3) -> np.ndarray:
    """Devuelve un array con el id de grupo (índice del miembro más chico) por elemento.

    Garantiza encontrar todos los pares con distancia <= max_distance solo si max_distance < BANDS.
    """
    if max_distance >= BANDS:
        raise ValueError(f"max_distance debe ser < {BANDS} para que el índice sea exacto")
    n = len(hashes)
    uf = UnionFind(n)
    mask = (1 << BAND_BITS) - 1
    for band in range(BANDS):
        buckets: dict[int, list[int]] = defaultdict(list)
        shift = band * BAND_BITS
        for i, h in enumerate(hashes):
            buckets[(h >> shift) & mask].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for a_idx in range(len(members)):
                a = members[a_idx]
                for b in members[a_idx + 1 :]:
                    if hamming(hashes[a], hashes[b]) <= max_distance:
                        uf.union(a, b)
    return np.array([uf.find(i) for i in range(n)], dtype=np.int64)
