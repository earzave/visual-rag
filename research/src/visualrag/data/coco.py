"""Descarga de COCO 2017 (imágenes train/val y anotaciones de captions)."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "http://images.cocodataset.org"
FILES = {
    "annotations": f"{BASE}/annotations/annotations_trainval2017.zip",
    "val2017": f"{BASE}/zips/val2017.zip",
    "train2017": f"{BASE}/zips/train2017.zip",
}


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description="Descarga COCO 2017")
    p.add_argument("--root", type=Path, default=Path("../data/coco"))
    p.add_argument("--only", nargs="*", choices=list(FILES), default=list(FILES))
    args = p.parse_args()
    for key in args.only:
        zpath = download(FILES[key], args.root / f"{key}.zip")
        marker = args.root / f".{key}.extracted"
        if not marker.exists():
            with zipfile.ZipFile(zpath) as z:
                z.extractall(args.root)
            marker.touch()
    print("COCO listo en", args.root)


if __name__ == "__main__":
    main()
