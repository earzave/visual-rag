"""Fase 3: curvas tasa-calidad de JPEG/WebP, CompressAI y un VQ-VAE pequeño (F3-T1..T4).

Uso: python experiments/f3_compression.py --config configs/f3_compression.yaml [--n-eval 50]
Salidas: results/f3/f3_curves.csv, f3_curves.png, f3_report.md, f3_<...>.json
Los métodos con torch se saltean con un aviso si torch/compressai no están instalados.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from visualrag.codecs import classic
from visualrag.eval.query_sets import load_split
from visualrag.tracking import write_run


def pareto_vs_reference(rows: list[dict], family: str, ref_family: str = "jpeg") -> list[dict]:
    """Para cada punto de `family`, compara SSIM con el JPEG interpolado al mismo bpp (H2)."""
    ref = sorted((r for r in rows if r["family"] == ref_family), key=lambda r: r["bpp"])
    xs, ys = [r["bpp"] for r in ref], [r["ssim"] for r in ref]
    out = []
    for r in rows:
        if r["family"] != family or not (xs[0] <= r["bpp"] <= xs[-1]):
            continue
        out.append({"method": r["method"], "bpp": r["bpp"], "ssim": r["ssim"],
                    "ssim_jpeg_same_bpp": float(np.interp(r["bpp"], xs, ys)),
                    "better_than_jpeg": r["ssim"] >= float(np.interp(r["bpp"], xs, ys))})
    return out


def run_vqvae(cfg: dict, train_paths, eval_paths, lpips_fn) -> list[dict]:
    from visualrag.codecs import vqvae as V
    from visualrag.eval.quality import all_metrics
    torch = V._torch()
    size, rows = cfg["image_size"], []
    for K in cfg["codebook_sizes"]:
        for seed in cfg["seeds"]:
            model, hist = V.train(train_paths[: cfg["n_train"]], size, cfg["epochs"], seed=seed, codebook_size=K)
            dev = next(model.parameters()).device
            mets: dict[str, list[float]] = {}
            all_idx = []
            with torch.no_grad():
                for p in eval_paths:
                    x = V.load_batch([p], size).to(dev)
                    rec, _, idx = model(x)
                    all_idx.append(idx[0].cpu().numpy())
                    ref = Image.fromarray(((x[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))
                    dec = Image.fromarray(((rec[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))
                    for k, v in all_metrics(ref, dec, lpips_fn).items():
                        mets.setdefault(k, []).append(v)
            idx_arr = np.stack(all_idx)
            fixed, ent = V.bits_per_image(idx_arr, K)
            # el codebook (K*dim*FP32) y el decoder son costo fijo, se amortizan en la galería
            rows.append({"method": f"vqvae_K{K}_s{seed}", "family": "vqvae", "param": K, "seed": seed,
                         "bytes": fixed / 8, "bytes_entropy": ent / 8, "bpp": fixed / (size * size),
                         "codebook_bytes": K * model.dim * 4,
                         **{k: float(np.mean(v)) for k, v in mets.items()}, "n_images": len(eval_paths)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/f3_compression.yaml"))
    ap.add_argument("--n-eval", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    _, paths = load_split(cfg, cfg["split"])
    rng = np.random.default_rng(cfg["seed"])
    n = args.n_eval or cfg["n_eval_images"]
    eval_paths = [paths[i] for i in sorted(rng.choice(len(paths), min(n, len(paths)), replace=False))]

    lpips_fn = None
    if cfg.get("lpips"):
        try:
            from visualrag.eval.quality import Lpips
            lpips_fn = Lpips()
        except ImportError:
            print("AVISO: sin torch/lpips; se omite LPIPS")

    rows: list[dict] = []
    for fmt, qs in cfg["classic"].items():
        rows += classic.sweep(eval_paths, fmt, qs, lpips_fn)
        if cfg.get("classic_resize"):  # referencia a resolución fija, comparable con la Fase 4
            rows += classic.sweep(eval_paths, fmt, qs, lpips_fn, resize=cfg["classic_resize"])

    ca = cfg.get("compressai", {})
    if ca.get("enabled"):
        try:
            from visualrag.codecs.compressai_codec import CompressAICodec, sweep as ca_sweep
            for q in ca["qualities"]:
                rows.append(ca_sweep(eval_paths, CompressAICodec(ca["model"], q), lpips_fn))
        except ImportError:
            print("AVISO: sin torch/compressai; se omite CompressAI")

    vq = cfg.get("vqvae", {})
    if vq.get("enabled"):
        try:
            _, train_paths = load_split(cfg, cfg["train_split"], vq["n_train"])
            rows += run_vqvae(vq, train_paths, eval_paths, lpips_fn)
        except ImportError:
            print("AVISO: sin torch; se omite el VQ-VAE")

    cols = sorted({k for r in rows for k in r})
    with open(out_dir / "f3_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    verdicts = {fam: pareto_vs_reference(rows, fam) for fam in {r["family"] for r in rows} - {"jpeg"}}
    write_run(out_dir, "f3_summary", cfg, cfg["seed"], {"rows": rows, "vs_jpeg": verdicts},
              {"n_eval_images": len(eval_paths)})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for fam in sorted({r["family"] for r in rows}):
            pts = sorted((r["bpp"], r["ssim"]) for r in rows if r["family"] == fam)
            ax.plot(*zip(*pts), marker="o", label=fam)
        ax.set_xlabel("bits por píxel")
        ax.set_ylabel("SSIM")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "f3_curves.png", dpi=150)
    except ImportError:
        pass
    lines = ["# Fase 3: curvas tasa-calidad", "", f"Imágenes evaluadas: {len(eval_paths)}", "",
             "| método | bytes | bpp | PSNR | SSIM | LPIPS |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in sorted(rows, key=lambda r: (r["family"], r["bpp"])):
        lines.append(f"| {r['method']} | {r['bytes']:.0f} | {r['bpp']:.3f} | {r.get('psnr', float('nan')):.2f} | "
                     f"{r.get('ssim', float('nan')):.4f} | {r.get('lpips', float('nan')):.4f} |")
    (out_dir / "f3_report.md").write_text("\n".join(lines))
    print(json.dumps({k: sum(v["better_than_jpeg"] for v in vs) for k, vs in verdicts.items()}))


if __name__ == "__main__":
    main()
