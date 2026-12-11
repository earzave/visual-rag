import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from visualrag.data.relevance_maps import bbox_mask, distinctiveness, load_boxes, scores_for
from visualrag.eval.adaptive import build_region_queries, h4_verdict, window_max_search, window_pool
from visualrag.quantization.adaptive import allocate_levels, bits_for_levels, decode_with_levels, side_info_bits
from visualrag.quantization.codebooks import RVQ


def test_allocate_levels_counts_and_order():
    rng = np.random.default_rng(0)
    scores = rng.random((5, 20))
    lv = allocate_levels(scores, [0.25, 0.5, 0.25])
    for row, sc in zip(lv, scores):
        assert sorted(np.bincount(row, minlength=4)[1:]) == [5, 5, 10]
        assert np.bincount(row)[1] == 5 and np.bincount(row)[2] == 10 and np.bincount(row)[3] == 5
        top = np.argsort(-sc)[:5]
        assert (row[top] == 3).all()
        assert (row[np.argsort(sc)[:5]] == 1).all()
    assert abs(lv.mean() - 2.0) < 1e-9
    try:
        allocate_levels(scores, [0.5, 0.2])
        assert False
    except ValueError:
        pass


def test_decode_with_levels_matches_rvq():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(800, 8)).astype(np.float32)
    rvq = RVQ([16, 16, 16], seed=0).fit(x)
    codes = rvq.encode(x[:100])
    full = decode_with_levels(rvq, codes, np.full(100, 3))
    assert np.allclose(full, rvq.decode(codes), atol=1e-5)
    one = decode_with_levels(rvq, codes, np.full(100, 1))
    assert np.allclose(one, rvq.books[0][codes[:, 0]], atol=1e-6)
    mixed = decode_with_levels(rvq, codes, np.array([1, 2, 3] * 33 + [3]))
    e = lambda d: float(((x[:100] - d) ** 2).mean())  # noqa: E731
    assert e(full) < e(mixed) < e(one)
    assert bits_for_levels(rvq, np.array([1, 3])) == (4 + 12) / 2
    assert side_info_bits(3)["fixed"] == 2 and side_info_bits(4)["fixed"] == 2
    assert abs(side_info_bits(3, np.array([1, 1, 2, 3]))["entropy"] - 1.5) < 1e-9


def test_relevance_maps(tmp_path):
    p = np.zeros((1, 4, 3), dtype=np.float32)
    p[0, :3] = [1, 0, 0]
    p[0, 3] = [0, 1, 0]
    d = distinctiveness(p)[0]
    assert d[3] > d[0]  # el parche distinto es el más distintivo
    info = {"w": 100, "h": 100, "boxes": [(1, 0, 0, 50, 50)]}
    m = bbox_mask(info, (4, 4)).reshape(4, 4)
    assert m[:2, :2].min() == 1.0 and m[2:, :].max() == 0.0 and m[:, 2:].max() == 0.0
    assert bbox_mask(None, (4, 4)).sum() == 0
    s = scores_for("random", [1, 2], np.zeros((2, 16, 3)), {}, (4, 4), seed=0)
    assert s.shape == (2, 16)
    root = tmp_path
    (root / "annotations").mkdir()
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps({
        "images": [{"id": 7, "width": 40, "height": 20}],
        "annotations": [{"image_id": 7, "category_id": 3, "bbox": [0, 0, 20, 10]}]}))
    db = load_boxes(root)
    assert db[7]["w"] == 40 and db[7]["boxes"] == [(3, 0, 0, 20, 10)]


def test_window_pool_and_max_search():
    g = np.zeros((3, 16, 4), dtype=np.float32)  # 4x4 grid
    g[1, 5] = [0, 0, 5, 0]  # una "región" distintiva en la imagen 1
    w = window_pool(g, (4, 4), win=2, stride=2)
    assert w.shape == (3, 4, 4)
    wn = w / np.clip(np.linalg.norm(w, axis=-1, keepdims=True), 1e-12, None)
    q = np.array([[0, 0, 1, 0]], dtype=np.float32)
    assert window_max_search(q, wn, 1)[0] == [1]
    assert 1 not in window_max_search(q, wn, 2, exclude=[1])[0]


def test_h4_verdict_logic():
    ok = h4_verdict({"a": [0.6, 0.62, 0.61]}, {"a": [0.5, 0.5, 0.5]})
    assert ok["a"]["supported"]
    mixed = h4_verdict({"a": [0.6, 0.49, 0.61]}, {"a": [0.5, 0.5, 0.5]})
    assert not mixed["a"]["supported"]
    noisy = h4_verdict({"a": [0.51, 0.6, 0.45]}, {"a": [0.5, 0.5, 0.4]})
    assert (np.array(noisy["a"]["gain_per_seed"]) > 0).all()  # gana en todas las semillas...
    assert noisy["a"]["mean_gain"] < noisy["a"]["seed_std"] and not noisy["a"]["supported"]  # ...pero dentro del ruido


D, GRID = 16, (4, 4)


def _patches(stem):
    r = np.random.default_rng(abs(hash(stem)) % 2**32)
    c = np.random.default_rng(7).normal(size=(10, D)) * 2
    return (c[r.integers(0, 10, 16)] + 0.2 * r.normal(size=(16, D))).astype(np.float16)


_A = np.random.default_rng(3).normal(size=(D, 24)).astype(np.float32)


def _clipvec(stem):
    v = _patches(stem).astype(np.float32).mean(0) @ _A
    return v / np.linalg.norm(v)


class FakePatch:
    name, dim, grid = "fakepatch", D, GRID

    def encode_paths(self, paths):
        return np.stack([_patches(Path(p).stem) for p in paths])

    def encode_images(self, images):
        return np.stack([_patches(str(im.getpixel((0, 0)))) for im in images])


class FakeClip:
    name, dim = "fakeclip", 24

    def encode_paths(self, paths):
        return np.stack([_clipvec(Path(p).stem) for p in paths])

    def encode_images(self, images):
        return np.random.default_rng(0).normal(size=(len(images), 24)).astype(np.float32)

    def encode_texts(self, texts):
        return np.stack([_clipvec(t.split("|")[0]) for t in texts])


def _make_coco(tmp_path, n_gal=40, n_train=80):
    root = tmp_path / "coco"
    (root / "val2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    rows, caps, anns, imgs = [], [], [], []
    for i in range(1, n_gal + n_train + 1):
        name = f"{i:012d}.jpg"
        Image.new("RGB", (64, 64), (i % 255, 9, 9)).save(root / "val2017" / name)
        rows.append(f"{name},x,0,0,{'gallery_test' if i <= n_gal else 'train_pool'}")
        imgs.append({"id": i, "width": 64, "height": 64})
        anns.append({"image_id": i, "category_id": 1 + i % 3, "bbox": [0, 0, 32, 32]})
        if i <= n_gal:
            caps.append({"image_id": i, "caption": f"{i:012d}|a"})
    (root / "annotations" / "captions_val2017.json").write_text(json.dumps({"annotations": caps}))
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps({"images": imgs, "annotations": anns}))
    csv_path = tmp_path / "s.csv"
    csv_path.write_text("file,sha256,phash,dup_group,split\n" + "\n".join(rows))
    return root, csv_path


def test_region_queries_exclude_source(tmp_path):
    from visualrag.data.relevance_maps import load_boxes
    root, _ = _make_coco(tmp_path)
    boxes = load_boxes(root)
    names = [f"{i:012d}.jpg" for i in range(1, 41)]
    qs = build_region_queries(FakeClip(), [root / "val2017" / n for n in names], list(range(1, 41)), boxes, 10, 0)
    assert qs.name == "region2img" and len(qs.qrels) == 10 and qs.vectors.shape == (10, 24)
    for qrel, ex in zip(qs.qrels, qs.exclude):
        assert ex not in qrel and len(qrel) > 0


def test_f5_pipeline_end_to_end(tmp_path, monkeypatch):
    root, csv_path = _make_coco(tmp_path)
    cfg = dict(coco_root=str(root), splits_csv=str(csv_path), split="gallery_test", train_split="train_pool",
               n_train_images=60, n_train_patches=900, out_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache"),
               seed=1, seeds=[0, 1, 2], k=5, n_image_queries=20, n_region_queries=15, min_jaccard=0.5, ridge_alpha=1e-4,
               clip={"model_name": "x", "pretrained": "y"}, patch={"model": "m", "size": 64},
               rvq={"ks": [8, 8, 8]}, relevance=["distinctiveness", "bbox_oracle", "random"],
               fractions=[[0.25, 0.5, 0.25]], window=2, stride=2)
    cp = tmp_path / "c.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["f5", "--config", str(cp)])
    spec = importlib.util.spec_from_file_location("f5", Path(__file__).parents[1] / "experiments" / "f5_adaptive.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(clip_factory=lambda s: FakeClip(), patch_factory=lambda s: FakePatch())
    run = json.loads((tmp_path / "out" / "f5_fakepatch.json").read_text())["metrics"]
    summ = run["summary"]
    assert set(summ) >= {"uniform_l1", "uniform_l2", "uniform_l3", "adaptive_random_25-50-25",
                         "adaptive_bbox_oracle_25-50-25", "adaptive_distinctiveness_25-50-25"}
    b = [summ[f"uniform_l{l}"]["mean_bytes"] for l in (1, 2, 3)]
    assert b[0] < b[1] < b[2]
    ad = summ["adaptive_bbox_oracle_25-50-25"]["mean_bytes"]
    assert b[1] < ad < b[2]  # mismo promedio de niveles que l2 + información lateral
    assert set(run["h4"]) == {"region2img", "text2img"}
    assert len(run["h4"]["region2img"]["adaptive_random_25-50-25"]["gain_per_seed"]) == 3
    assert (tmp_path / "out" / "f5_summary.csv").exists()


def test_export_artifacts_and_service_load(tmp_path, monkeypatch):
    from visualrag.service.artifacts import load_codec
    root, csv_path = _make_coco(tmp_path)
    cfg = dict(coco_root=str(root), splits_csv=str(csv_path), train_split="train_pool", n_train_images=60,
               n_train_patches=900, cache_dir=str(tmp_path / "cache"), seed=1, seeds=[0], ridge_alpha=1e-4,
               clip={"model_name": "x", "pretrained": "y"}, patch={"model": "m", "size": 64},
               methods=[{"method": "vq", "k": 16}])
    cp = tmp_path / "c.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "art"
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cp), "--method", "vq_k16", "--out", str(out)])
    spec = importlib.util.spec_from_file_location("exp", Path(__file__).parents[1] / "experiments" / "export_artifacts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(clip_factory=lambda s: FakeClip(), patch_factory=lambda s: FakePatch())
    assert (out / "codebook.npz").exists() and (out / "ridge.npz").exists()
    codec = load_codec(out, FakePatch(), window=2, stride=2)
    codes = codec.encode(Image.new("RGB", (64, 64), (10, 20, 30)))
    assert codes.shape == (16, 1) and codec.embedding(codes).shape == (24,)
    assert codec.window_vectors(codes).shape == (4, 24)
