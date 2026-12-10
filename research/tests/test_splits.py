import numpy as np

from visualrag.data.dedup import duplicate_groups, hamming
from visualrag.data.splits import GALLERY_TEST, GALLERY_VAL, TRAIN_POOL, assign_splits


def _flip(h: int, bits: list[int]) -> int:
    for b in bits:
        h ^= 1 << b
    return h


def test_near_duplicates_grouped_and_distant_separated():
    rng = np.random.default_rng(0)
    base = int(rng.integers(0, 2**63))
    other = int(rng.integers(0, 2**63))
    hashes = [base, _flip(base, [1, 20, 40]), _flip(base, [1, 20, 40, 60]), other]
    g = duplicate_groups(hashes, max_distance=3)
    assert g[0] == g[1]
    assert hamming(hashes[0], hashes[2]) == 4  # fuera del umbral directo con base
    assert g[3] == 3 and g[3] != g[0]


def test_transitive_chain_is_one_group():
    h0 = 0
    h1 = _flip(h0, [0, 17, 33])
    h2 = _flip(h1, [5, 22, 50])
    g = duplicate_groups([h0, h1, h2], max_distance=3)
    assert len(set(g.tolist())) == 1


def test_matches_bruteforce():
    rng = np.random.default_rng(1)
    base = [int(x) for x in rng.integers(0, 2**63, size=40)]
    hashes = base + [_flip(b, [int(i) for i in rng.integers(0, 64, size=2)]) for b in base[:15]]
    g = duplicate_groups(hashes, max_distance=3)
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if hamming(hashes[i], hashes[j]) <= 3:
                assert g[i] == g[j]


def test_splits_never_break_groups_and_are_deterministic():
    rng = np.random.default_rng(2)
    groups = rng.integers(0, 400, size=1000).astype(np.int64)
    s1 = assign_splits(groups, gallery_size=300, val_fraction=0.2, seed=7)
    s2 = assign_splits(groups, gallery_size=300, val_fraction=0.2, seed=7)
    assert (s1 == s2).all()
    for g in np.unique(groups):
        assert len(set(s1[groups == g])) == 1
    n_gallery = np.isin(s1, [GALLERY_VAL, GALLERY_TEST]).sum()
    assert 300 <= n_gallery < 300 + 100
    assert (s1 == TRAIN_POOL).sum() == 1000 - n_gallery
