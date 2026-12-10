"""Lectura de anotaciones COCO 2017 (captions y categorías por imagen)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def image_id_from_name(name: str) -> int:
    return int(Path(name).stem)


def resolve_image_path(coco_root: Path, name: str) -> Path:
    for sub in ("val2017", "train2017"):
        p = coco_root / sub / name
        if p.exists():
            return p
    raise FileNotFoundError(name)


def load_captions(coco_root: Path) -> dict[int, list[str]]:
    caps: dict[int, list[str]] = defaultdict(list)
    for split in ("train2017", "val2017"):
        f = coco_root / "annotations" / f"captions_{split}.json"
        if f.exists():
            for a in json.loads(f.read_text())["annotations"]:
                caps[a["image_id"]].append(a["caption"].strip())
    return dict(caps)


def load_categories(coco_root: Path) -> dict[int, set[int]]:
    cats: dict[int, set[int]] = defaultdict(set)
    for split in ("train2017", "val2017"):
        f = coco_root / "annotations" / f"instances_{split}.json"
        if f.exists():
            for a in json.loads(f.read_text())["annotations"]:
                cats[a["image_id"]].add(a["category_id"])
    return dict(cats)
