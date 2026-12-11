import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from visualrag.codecs import classic
from visualrag.eval.quality import psnr, ssim


def _img(path, seed=0, size=(96, 64)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size[1] // 8, size[0] // 8, 3), dtype=np.uint8)
    Image.fromarray(base).resize(size, Image.BICUBIC).save(path)


def test_quality_metrics_identity_and_noise(tmp_path):
    p = tmp_path / "a.png"
    _img(p)
    a = Image.open(p).convert("RGB")
    assert psnr(a, a) == float("inf") and abs(ssim(a, a) - 1.0) < 1e-6
    noisy = Image.fromarray(np.clip(np.asarray(a, dtype=np.int16) + 20, 0, 255).astype(np.uint8))
    assert 10 < psnr(a, noisy) < 40 and ssim(a, noisy) < 1.0


def test_jpeg_sweep_monotonic(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        _img(p, i)
        paths.append(p)
    rows = classic.sweep(paths, "jpeg", [10, 50, 90])
    assert [r["bytes"] for r in rows] == sorted(r["bytes"] for r in rows)
    assert rows[0]["psnr"] < rows[-1]["psnr"] and rows[0]["ssim"] < rows[-1]["ssim"]
    assert all(r["n_images"] == 3 for r in rows)
    webp = classic.sweep(paths, "webp", [30, 80])
    assert webp[0]["bytes"] < webp[1]["bytes"]


def test_f3_pipeline_classic_only(tmp_path, monkeypatch):
    root = tmp_path / "coco"
    (root / "val2017").mkdir(parents=True)
    rows = []
    for i in range(1, 9):
        name = f"{i:012d}.jpg"
        _img(root / "val2017" / name, i)
        rows.append(f"{name},x,0,0,gallery_test")
    csv_path = tmp_path / "s.csv"
    csv_path.write_text("file,sha256,phash,dup_group,split\n" + "\n".join(rows))
    cfg = dict(coco_root=str(root), splits_csv=str(csv_path), split="gallery_test", train_split="train_pool",
               out_dir=str(tmp_path / "out"), seed=1, n_eval_images=5, lpips=False,
               classic={"jpeg": [20, 60, 90], "webp": [20, 60, 90]},
               compressai={"enabled": False}, vqvae={"enabled": False})
    cp = tmp_path / "c.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["f3", "--config", str(cp)])
    spec = importlib.util.spec_from_file_location("f3", Path(__file__).parents[1] / "experiments" / "f3_compression.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
    assert (tmp_path / "out" / "f3_curves.csv").exists() and (tmp_path / "out" / "f3_report.md").exists()


def test_vqvae_smoke():
    torch = pytest.importorskip("torch")
    from visualrag.codecs import vqvae as V
    m = V.build_model(codebook_size=16, dim=8, hidden=16)
    x = torch.randn(2, 3, 64, 64)
    rec, commit, idx = m(x)
    assert rec.shape == x.shape and idx.shape == (2, 8, 8)
    fixed, ent = V.bits_per_image(idx.numpy(), 16)
    assert fixed == 64 * 4 and 0 <= ent <= fixed + 1e-6
    assert m.decode_indices(idx).shape == x.shape
