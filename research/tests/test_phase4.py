import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from visualrag.eval.shared_codebook import (RidgeMap, code_bytes_per_image, feature_error, h2_verdict,
                                            h3_verdict, pool_patches, total_bytes_per_image)
from visualrag.quantization.codebooks import (RVQ, VQ, Hierarchical, entropy_bits_per_patch, fit_method,
                                              l2norm)


def _feats(n=3000, d=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(40, d)) * 2
    return (centers[rng.integers(0, 40, n)] + 0.3 * rng.normal(size=(n, d))).astype(np.float32)


def _err(x, y):
    return float(((x - y) ** 2).sum(1).mean())


def test_vq_more_codes_less_error_and_bits():
    x = _feats()
    e = {}
    for k in (4, 32, 128):
        m = VQ(k, seed=0).fit(x)
        e[k] = _err(x, m.decode(m.encode(x)))
        assert m.bits_per_patch == np.log2(k)
        assert m.shared_bytes == k * x.shape[1] * 2
    assert e[4] > e[32] > e[128]


def test_rvq_levels_reduce_error():
    x = _feats()
    m = RVQ([16, 16, 16], seed=0).fit(x)
    errs = [_err(x, m.decode(m.encode(x, levels=l))) for l in (1, 2, 3)]
    assert errs[0] > errs[1] > errs[2]
    assert m.bits_per_patch == 12 and m.encode(x).shape == (len(x), 3)


def test_hierarchical_shapes_and_beats_flat_semantic():
    x = _feats()
    sem = l2norm(x)
    h = Hierarchical(8, 8, seed=0).fit(sem, x)
    c = h.encode(sem, x)
    assert c.shape == (len(x), 2) and c[:, 0].max() < 8 and c[:, 1].max() < 8
    flat8 = VQ(8, seed=0).fit(x)
    assert _err(x, h.decode(c)) < _err(x, flat8.decode(flat8.encode(x)))
    assert h.bits_per_patch == 6
    ent = entropy_bits_per_patch(c, [8, 8])
    assert 0 < ent <= 6.0 + 1e-9


def test_fit_method_dispatch():
    x = _feats(600)
    for spec, ncols in [({"method": "vq", "k": 8}, 1), ({"method": "rvq", "ks": [8, 8]}, 2),
                        ({"method": "hier", "k_sem": 4, "k_tex": 4}, 2)]:
        m, ed, ks = fit_method(spec, x, 0)
        codes, dec = ed(x[:50])
        assert codes.shape == (50, ncols) and dec.shape == (50, x.shape[1]) and len(ks) == ncols


def test_bytes_accounting():
    assert code_bytes_per_image(10, 256) == 320
    t = total_bytes_per_image(10, 256, shared_bytes=1_000_000, n_gallery=10_000, extra_shared_bytes=500_000)
    assert t["code_bytes"] == 320 and abs(t["shared_amortized"] - 150.0) < 1e-9 and abs(t["total"] - 470.0) < 1e-9
    # el costo del codebook importa: con galería chica domina
    small = total_bytes_per_image(10, 256, 1_000_000, 100)
    assert small["total"] > 10_000


def test_ridge_recovers_linear_map_and_feature_error():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 12)).astype(np.float32)
    w = rng.normal(size=(12, 6)).astype(np.float32)
    y = x @ w
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    r = RidgeMap(1e-6).fit(x, y)
    pred = r.predict(x)
    assert float((pred * y).sum(1).mean()) > 0.99
    assert feature_error(x, x)["rel_mse"] == 0.0 and abs(feature_error(x, x)["cosine"] - 1) < 1e-5
    assert pool_patches(np.ones((3, 4, 5), dtype=np.float16)).shape == (3, 5)


def test_h2_and_h3_verdicts():
    jpeg = [{"bytes": b, "ssim": s, "lpips": l} for b, s, l in [(5000, .8, .3), (20000, .9, .15), (60000, .97, .05)]]
    good = [{"method": "a", "bytes": 10000, "ssim": .9, "lpips": .1}]
    bad = good + [{"method": "b", "bytes": 30000, "ssim": .8, "lpips": .2}]
    assert h2_verdict(good, jpeg)["supported"] and not h2_verdict(bad, jpeg)["supported"]
    assert h2_verdict([{"method": "x", "bytes": 1, "ssim": 1, "lpips": 0}], jpeg)["comparable_points"] == 0
    base = {"metrics": {"text2img": {"recall@10": .6}, "img2img_jpeg50": {"recall@10": .9}}, "total_bytes": 100_000}
    sh = {"metrics": {"text2img": {"recall@10": .58}, "img2img_jpeg50": {"recall@10": .88}}, "total_bytes": 40_000}
    v = h3_verdict(sh, base)
    assert v["fewer_bytes"] and v["recall_ok"] and v["pending_reconstruction"] and not v["supported"]
    assert h3_verdict({**sh, "recon_not_worse": True}, base)["supported"]
    assert not h3_verdict({**sh, "recon_not_worse": True, "total_bytes": 200_000}, base)["supported"]


D, GRID = 16, (4, 4)


def _patches(stem: str) -> np.ndarray:
    r = np.random.default_rng(abs(hash(stem)) % 2**32)
    c = np.random.default_rng(7).normal(size=(10, D)) * 2
    return (c[r.integers(0, 10, GRID[0] * GRID[1])] + 0.2 * r.normal(size=(16, D))).astype(np.float16)


_A = np.random.default_rng(3).normal(size=(D, 24)).astype(np.float32)


def _clipvec(stem):
    v = _patches(stem).astype(np.float32).mean(0) @ _A
    return v / np.linalg.norm(v)


class FakePatch:
    name, dim, grid = "fakepatch", D, GRID

    def encode_paths(self, paths):
        return np.stack([_patches(Path(p).stem) for p in paths])


class FakeClip:
    name, dim = "fakeclip", 24

    def encode_paths(self, paths):
        return np.stack([_clipvec(Path(p).stem) for p in paths])

    def encode_images(self, images):
        return np.random.default_rng(0).normal(size=(len(images), 24)).astype(np.float32)

    def encode_texts(self, texts):
        return np.stack([_clipvec(t.split("|")[0]) for t in texts])


def test_f4_pipeline_end_to_end(tmp_path, monkeypatch):
    root = tmp_path / "coco"
    (root / "val2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    rows, caps, insts = [], [], []
    for i in range(1, 161):
        name = f"{i:012d}.jpg"
        Image.new("RGB", (32, 32), (i % 255, 9, 9)).save(root / "val2017" / name)
        split = "gallery_test" if i <= 60 else "train_pool"
        rows.append(f"{name},x,0,0,{split}")
        if i <= 60:
            caps.append({"image_id": i, "caption": f"{i:012d}|a"})
            insts.append({"image_id": i, "category_id": 1 + i % 3})
    (root / "annotations" / "captions_val2017.json").write_text(json.dumps({"annotations": caps}))
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps({"annotations": insts}))
    csv_path = tmp_path / "s.csv"
    csv_path.write_text("file,sha256,phash,dup_group,split\n" + "\n".join(rows))
    cfg = dict(coco_root=str(root), splits_csv=str(csv_path), split="gallery_test", train_split="train_pool",
               n_train_images=100, n_train_patches=1600, out_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache"),
               seed=1, seeds=[0, 1], k=5, n_image_queries=20, min_jaccard=0.5, ridge_alpha=1e-4,
               clip={"model_name": "x", "pretrained": "y"}, patch={"model": "m", "size": 64},
               baseline_jpeg_quality=75,
               methods=[{"method": "vq", "k": 16}, {"method": "rvq", "ks": [8, 8]},
                        {"method": "hier", "k_sem": 4, "k_tex": 4}])
    cp = tmp_path / "c.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["f4", "--config", str(cp)])
    spec = importlib.util.spec_from_file_location("f4", Path(__file__).parents[1] / "experiments" / "f4_shared_codebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(clip_factory=lambda s: FakeClip(), patch_factory=lambda s: FakePatch())
    run = json.loads((tmp_path / "out" / "f4_fakepatch.json").read_text())
    names = [m["method"] for m in run["metrics"]["methods"]]
    assert names == ["vq_k16", "rvq_8x8", "hier_s4_t4"]
    vq = run["metrics"]["methods"][0]
    assert vq["search"]["text2img"]["recall@5"][0] > 0.5 and len(vq["per_seed"]) == 2
    assert (tmp_path / "out" / "f4_summary.csv").exists() and (tmp_path / "out" / "f4_report.md").exists()


def test_feature_decoder_smoke():
    import pytest
    torch = pytest.importorskip("torch")
    from visualrag.codecs.feature_decoder import build_decoder, n_params_bytes, to_grid
    d = build_decoder(dim=8, hidden=16)
    x = to_grid(np.random.default_rng(0).normal(size=(2, 256, 8)))
    assert d(x).shape == (2, 3, 224, 224) and n_params_bytes(d) > 0


def test_classic_sweep_resize(tmp_path):
    from visualrag.codecs import classic
    p = tmp_path / "a.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 90, 3), dtype=np.uint8)).save(p)
    rows = classic.sweep([p], "jpeg", [50], resize=32)
    assert rows[0]["family"] == "jpeg_32" and rows[0]["bpp"] > 0
