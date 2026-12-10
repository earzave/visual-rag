"""Genera splits versionados + reporte de duplicados.

Salida (en --out, por defecto results/splits/):
  splits.csv            image_id, file, sha256, phash, dup_group, split
  duplicates_report.json  estadísticas de grupos de duplicados
  splits_config.json    parámetros y semilla usados
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from .dedup import duplicate_groups
from .splits import assign_splits


def _hash_one(path: str) -> tuple[str, str, int]:
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with Image.open(path) as im:
        ph = int(str(imagehash.phash(im.convert("RGB"), hash_size=8)), 16)
    return path, sha, ph


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/splits.yaml"))
    p.add_argument("--limit", type=int, default=None, help="solo para pruebas rápidas")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    root = Path(cfg["coco_root"])
    files = sorted([*(root / "train2017").glob("*.jpg"), *(root / "val2017").glob("*.jpg")])
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No hay imágenes en {root}; corré visualrag-coco primero")

    with ProcessPoolExecutor() as ex:
        rows = list(tqdm(ex.map(_hash_one, map(str, files), chunksize=64), total=len(files), desc="hash"))

    # sha256 idéntico => duplicado exacto (también cae en la misma componente por phash=distancia 0)
    hashes = [r[2] for r in rows]
    groups = duplicate_groups(hashes, max_distance=cfg["phash_max_distance"])
    splits = assign_splits(
        groups, cfg["gallery_size"], cfg["val_fraction"], seed=cfg["seed"]
    )

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256", "phash", "dup_group", "split"])
        for (path, sha, ph), g, s in zip(rows, groups, splits):
            w.writerow([Path(path).name, sha, f"{ph:016x}", int(g), s])

    sizes = Counter(Counter(groups.tolist()).values())
    report = {
        "n_images": len(rows),
        "n_groups": int(len(set(groups.tolist()))),
        "n_images_in_duplicate_groups": int(sum(k * v for k, v in sizes.items() if k > 1)),
        "group_size_histogram": {str(k): v for k, v in sorted(sizes.items())},
        "split_counts": dict(Counter(splits.tolist())),
        "exact_duplicate_sha256": len(rows) - len({r[1] for r in rows}),
    }
    (out / "duplicates_report.json").write_text(json.dumps(report, indent=2))
    (out / "splits_config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
