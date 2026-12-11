"""Genera imágenes sintéticas de ejemplo (formas de colores) para pruebas de integración sin COCO."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLORS = {"rojo": (220, 30, 30), "verde": (30, 200, 60), "azul": (40, 60, 220), "amarillo": (235, 220, 40),
          "cian": (30, 210, 220), "magenta": (210, 40, 200)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("../data/sample"))
    ap.add_argument("--per-color", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n = 0
    for name, rgb in COLORS.items():
        for j in range(a.per_color):
            im = Image.new("RGB", (160, 120), tuple(int(c * 0.35) for c in rgb))
            d = ImageDraw.Draw(im)
            x, y = int(rng.integers(10, 80)), int(rng.integers(10, 50))
            d.ellipse((x, y, x + 60, y + 50), fill=rgb)
            im.save(a.out / f"{name}_{j}.png")
            n += 1
    print(f"{n} imágenes en {a.out}")


if __name__ == "__main__":
    main()
