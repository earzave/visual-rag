"""F3-T5: ¿sirven las features del compresor por sí solas para buscar? (antecedente: Luo 2024 dice que no).

Embebe la galería con el latente `y` de CompressAI (pooling global) y evalúa imagen→imagen por
transformaciones y por categorías con las mismas consultas y qrels que el resto del proyecto.
Requiere torch + compressai. NO se pudo ejecutar en el entorno de desarrollo: validar en tu máquina.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from visualrag.codecs.compressai_codec import CompressAICodec
from visualrag.data.relevance import category_qrels, transform_qrels
from visualrag.data.transforms import TRANSFORMS
from visualrag.eval.metrics import aggregate
from visualrag.eval.query_sets import cached, prepare_inputs
from visualrag.eval.search_eval import exact_search
from visualrag.tracking import write_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f1_baseline.yaml"))
    ap.add_argument("--model", default="bmshj2018-hyperprior")
    ap.add_argument("--quality", type=int, default=3)
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    k = cfg["k"]
    inp = prepare_inputs(cfg, a.max_images)
    codec = CompressAICodec(a.model, a.quality)
    cache = Path(cfg["cache_dir"])

    def embed_paths():
        out = []
        for p in inp.paths:
            with Image.open(p) as im:
                out.append(codec.features(im.convert("RGB")))
        return np.stack(out)

    gallery = cached(cache / f"{codec.name}_{len(inp.ids)}_gallery.npy", embed_paths)
    res = {}
    for tname, fn in TRANSFORMS.items():
        def embed_q(fn=fn):
            out = []
            for p in inp.q_pos:
                with Image.open(inp.paths[p]) as im:
                    out.append(codec.features(fn(im.convert("RGB"))))
            return np.stack(out)
        qv = cached(cache / f"{codec.name}_{len(inp.ids)}_q_{tname}.npy", embed_q)
        res[f"img2img_{tname}"] = aggregate(exact_search(gallery, qv, k), transform_qrels(inp.q_pos), k)
    res["img2img_category"] = aggregate(
        exact_search(gallery, gallery[inp.q_pos], k, exclude=inp.q_pos),
        category_qrels(inp.cat_sets, inp.q_pos, cfg["min_jaccard"]), k)
    write_run(Path(cfg["out_dir"]).parent / "f3", f"f3_compressor_search_{codec.name}", cfg, cfg["seed"], res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
