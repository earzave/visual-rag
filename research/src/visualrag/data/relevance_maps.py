"""Mapas de relevancia por parche (F5-T1).

- `distinctiveness`: saliencia calculada de las propias features (alejamiento del promedio de la imagen).
- `bbox_oracle`: cobertura de los bounding boxes de COCO; requiere anotaciones, por lo que es una
  cota superior (oracle) y no un método desplegable.
- `random`: control; si "adaptativo aleatorio" rinde igual que uno informado, la ganancia no viene
  de la relevancia sino de la asignación variable.
- (pendiente) atención de DINOv2: requiere torch; se puede enchufar como otra función de scores.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def distinctiveness(patches: np.ndarray) -> np.ndarray:
    """(n, P, D) → (n, P): 1 - coseno entre cada parche y el promedio de su imagen."""
    x = patches.astype(np.float32)
    mean = x.mean(axis=1, keepdims=True)
    num = (x * mean).sum(-1)
    den = np.linalg.norm(x, axis=-1) * np.linalg.norm(mean, axis=-1) + 1e-12
    return 1.0 - num / den


def random_scores(n: int, P: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((n, P))


def load_boxes(coco_root: Path) -> dict[int, dict]:
    """image_id → {"w", "h", "boxes": [(category_id, x, y, w, h), ...]}."""
    db: dict[int, dict] = defaultdict(lambda: {"w": 0, "h": 0, "boxes": []})
    for split in ("train2017", "val2017"):
        f = Path(coco_root) / "annotations" / f"instances_{split}.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        for im in data["images"]:
            db[im["id"]]["w"], db[im["id"]]["h"] = im["width"], im["height"]
        for a in data["annotations"]:
            db[a["image_id"]]["boxes"].append((a["category_id"], *a["bbox"]))
    return dict(db)


def bbox_mask(info: dict | None, grid: tuple[int, int]) -> np.ndarray:
    """Fracción de cada parche cubierta por algún bbox (0..1), flatten (P,)."""
    gh, gw = grid
    mask = np.zeros((gh, gw), dtype=np.float32)
    if not info or not info["w"] or not info["h"]:
        return mask.ravel()
    for _, x, y, w, h in info["boxes"]:
        x0, x1 = x / info["w"] * gw, (x + w) / info["w"] * gw
        y0, y1 = y / info["h"] * gh, (y + h) / info["h"] * gh
        for r in range(max(int(y0), 0), min(int(np.ceil(y1)), gh)):
            for c in range(max(int(x0), 0), min(int(np.ceil(x1)), gw)):
                ov = (min(x1, c + 1) - max(x0, c)) * (min(y1, r + 1) - max(y0, r))
                mask[r, c] = max(mask[r, c], max(ov, 0.0))
    return mask.ravel()


def bbox_oracle(ids: list[int], boxes_db: dict, grid: tuple[int, int], seed: int = 0) -> np.ndarray:
    """(n, P). Desempata con ruido mínimo para que el orden dentro de cada región sea estable."""
    m = np.stack([bbox_mask(boxes_db.get(i), grid) for i in ids])
    return m + 1e-6 * np.random.default_rng(seed).random(m.shape)


def scores_for(kind: str, ids: list[int], patches: np.ndarray, boxes_db: dict, grid: tuple[int, int],
               seed: int = 0) -> np.ndarray:
    if kind == "distinctiveness":
        return distinctiveness(patches)
    if kind == "bbox_oracle":
        return bbox_oracle(ids, boxes_db, grid, seed)
    if kind == "random":
        return random_scores(len(ids), patches.shape[1], seed)
    raise ValueError(kind)
