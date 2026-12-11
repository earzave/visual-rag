import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from visualrag.eval.embedding_compression import (evaluate_quantizer, h1_verdict,
                                                  relative_to_baseline, rerank_search)
from visualrag.eval.search_eval import QuerySet, exact_search
from visualrag.quantization.embeddings import PQ, Fp16, Fp32, Int8, build


def _clustered(n=600, d=64, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(20, d))
    x = centers[rng.integers(0, 20, n)] + 0.3 * rng.normal(size=(n, d))
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_byte_accounting():
    d = 64
    assert Fp32(d).bytes_per_vector == 256 and Fp16(d).bytes_per_vector == 128
    i8 = Int8(d)
    assert i8.bytes_per_vector == 64 and i8.shared_bytes == 512
    pq = PQ(d, m=8, nbits=8)
    assert pq.bytes_per_vector == 8 and pq.shared_bytes == 8 * 256 * 8 * 4
    assert abs(pq.total_bytes_per_vector(10_000) - (8 + pq.shared_bytes / 10_000)) < 1e-9
    assert PQ(d, m=8, nbits=4).bytes_per_vector == 4


def test_roundtrip_error_ordering():
    x = _clustered()
    err = {}
    for spec in [{"method": "fp16"}, {"method": "int8"}, {"method": "pq", "m": 16}]:
        q = build(spec, 64).fit(x)
        err[q.name] = float(np.mean((q.decode(q.encode(x)) - x) ** 2))
    assert err["fp16"] < err["int8"] < err["pq_m16_b8"]


def test_rerank_recovers_quality_and_verdict():
    x = _clustered(seed=1)
    gallery = x
    qpos = list(range(0, 600, 6))
    qs = QuerySet("text2img", x[qpos] + 0.05 * np.random.default_rng(2).normal(size=(len(qpos), 64)).astype(np.float32),
                  [{p: 1.0} for p in qpos])
    qs2 = QuerySet("img2img_jpeg50", qs.vectors, qs.qrels)
    res = {}
    for spec in [{"method": "fp32"}, {"method": "fp16"}, {"method": "pq", "m": 4}]:
        q = build(spec, 64, 0)
        res[q.name] = evaluate_quantizer(q, gallery, gallery, [qs, qs2], k=10)
    q = build({"method": "pq", "m": 4}, 64, 0)
    r = evaluate_quantizer(q, gallery, gallery, [qs, qs2], k=10, rerank_shortlist=60)
    r["total_bytes_per_vector"] += 64 * 4
    res["pq_m4_b8+rerank"] = r
    relative_to_baseline(res)
    assert res["fp16"]["compression"] == 2.0
    assert res["pq_m4_b8+rerank"]["rel"]["text2img"]["recall"] >= res["pq_m4_b8"]["rel"]["text2img"]["recall"]
    v = h1_verdict(res, min_ratio=8.0, min_rel_recall=0.95)
    assert "fp16" not in v["methods_meeting_criteria"]  # 2x no alcanza 8x
    assert set(v) >= {"supported", "best_at_min_ratio", "criteria"}


class FakeEncoder:
    name, dim = "fake-enc", 32

    def _v(self, key):
        r = np.random.default_rng(abs(hash(key)) % 2**32)
        v = r.normal(size=self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_paths(self, paths):
        return np.stack([self._v(Path(p).stem) for p in paths])

    def encode_images(self, images):
        return np.stack([self._v(i) for i in range(len(images))])

    def encode_texts(self, texts):
        return np.stack([self._v(t.split("|")[0]) for t in texts])


def test_f2_pipeline_end_to_end(tmp_path, monkeypatch):
    root = tmp_path / "coco"
    (root / "val2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    rows, caps, insts = [], [], []
    for i in range(1, 121):
        name = f"{i:012d}.jpg"
        Image.new("RGB", (32, 32), (i * 3 % 255, 9, 9)).save(root / "val2017" / name)
        split = "gallery_test" if i <= 60 else "train_pool"
        rows.append(f"{name},x,0,0,{split}")
        if i <= 60:
            caps.append({"image_id": i, "caption": f"{i:012d}|a"})
            insts.append({"image_id": i, "category_id": 1 + i % 3})
    (root / "annotations" / "captions_val2017.json").write_text(json.dumps({"annotations": caps}))
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps({"annotations": insts}))
    csv_path = tmp_path / "splits.csv"
    csv_path.write_text("file,sha256,phash,dup_group,split\n" + "\n".join(rows))
    cfg = dict(coco_root=str(root), splits_csv=str(csv_path), split="gallery_test", train_split="train_pool",
               n_train=60, out_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache"), seed=1, k=5,
               n_image_queries=20, min_jaccard=0.5, rerank_shortlist=20,
               encoder={"model_name": "x", "pretrained": "y"},
               methods=[{"method": "fp32"}, {"method": "fp16"}, {"method": "int8"},
                        {"method": "pq", "m": 4, "nbits": 4}, {"method": "pq", "m": 8, "nbits": 4}])
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["f2", "--config", str(cp)])
    spec = importlib.util.spec_from_file_location("f2", Path(__file__).parents[1] / "experiments" / "f2_embeddings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(encoder_factory=lambda s: FakeEncoder())
    out = tmp_path / "out"
    assert (out / "f2_curve.csv").exists() and (out / "f2_report.md").exists()
    run = json.loads((out / "f2_fake-enc.json").read_text())
    assert run["metrics"]["methods"]["fp32"]["compression"] == 1.0
    assert "pq_m4_b4+rerank" in run["metrics"]["methods"]
