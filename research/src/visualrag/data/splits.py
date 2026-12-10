"""Asignación de splits a nivel de grupo de duplicados (nunca se parte un grupo)."""
from __future__ import annotations

import numpy as np

TRAIN_POOL = "train_pool"
GALLERY_VAL = "gallery_val"
GALLERY_TEST = "gallery_test"


def assign_splits(
    group_ids: np.ndarray,
    gallery_size: int = 10_000,
    val_fraction: float = 0.2,
    seed: int = 0,
) -> np.ndarray:
    """Devuelve un array de strings con el split de cada imagen.

    - La galería (gallery_val + gallery_test) tiene ~gallery_size imágenes.
    - El resto (train_pool) sirve para entrenar codebooks/compresores: disjunto de la galería.
    - Se baraja por grupo, de modo que un grupo de casi-duplicados cae completo en un solo split.
    """
    rng = np.random.default_rng(seed)
    unique_groups, counts = np.unique(group_ids, return_counts=True)
    order = rng.permutation(len(unique_groups))
    unique_groups, counts = unique_groups[order], counts[order]

    gallery_groups: list[int] = []
    total = 0
    for g, c in zip(unique_groups, counts):
        if total >= gallery_size:
            break
        gallery_groups.append(g)
        total += c

    n_val_target = int(round(total * val_fraction))
    val_groups: set[int] = set()
    acc = 0
    count_of = dict(zip(unique_groups.tolist(), counts.tolist()))
    for g in gallery_groups:
        if acc >= n_val_target:
            break
        val_groups.add(int(g))
        acc += count_of[int(g)]
    gallery_set = {int(g) for g in gallery_groups}

    out = np.empty(len(group_ids), dtype=object)
    for i, g in enumerate(group_ids.tolist()):
        if g in val_groups:
            out[i] = GALLERY_VAL
        elif g in gallery_set:
            out[i] = GALLERY_TEST
        else:
            out[i] = TRAIN_POOL
    return out
