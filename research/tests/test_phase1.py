import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from visualrag.data.ingest import InvalidImage, inspect_image, original_key
from visualrag.data.relevance import category_qrels
from visualrag.data.transforms import TRANSFORMS
from visualrag.eval.metrics import aggregate, query_metrics
from visualrag.eval.search_eval import QuerySet, evaluate_query_sets, exact_search
from visualrag.eval.storage import measure_storage
from visualrag.index.qdrant_index import GlobalIndex, collection_name, make_client


def test_metrics_binary_and_graded():
    m = query_metrics([5, 1, 2], {1: 1.0}, k=3)
    assert m["mrr@3"] == 0.5 and m["recall@3"] == 1.0 and m["hit@3"] == 1.0
    assert abs(m["ndcg@3"] - 1 / np.log2(3)) < 1e-9
    g = query_metrics([1, 2], {1: 1.0, 2: 0.5, 3: 0.5}, k=2)
    assert g["recall@2"] == 2 / 3 and g["recall_capped@2"] == 1.0
    a = aggregate([[1], [9]], [{1: 1.0}, {}], k=1)
    assert a["n_queries"] == 1 and a["n_skipped"] == 1


def test_category_qrels_excludes_self_and_thresholds():
    sets = [{1, 2}, {1, 2}, {1}, {3}, set()]
    q = category_qrels(sets, [0, 4], min_jaccard=0.5)
    assert q[0] == {1: 1.0, 2: 0.5}  # self (0) excluido; {3} no comparte; {1} jaccard .5
    assert q[1] == {}  # consulta sin categorías


def test_exact_search_and_qdrant_agree_and_exclude_self():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(200, 16)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    idx = GlobalIndex(make_client(":memory:"), collection_name("ViT-B/32 test"), 16)
    assert idx.name == "global_vit_b_32_test_fp32"
    idx.recreate()
    idx.upsert(list(range(200)), g, [{"i": i} for i in range(200)])
    qpos = [3, 50, 120]
    qs = QuerySet("self", g[qpos], [{p: 1.0} for p in qpos])
    res = evaluate_query_sets(idx, g, [qs], k=5)["self"]
    assert res["mrr@5"] == 1.0 and res["exact_recall@5"] == 1.0
    ex = exact_search(g, g[qpos], 5, exclude=qpos)
    qd, _ = idx.search_many(g[qpos], 5, exclude=qpos)
    assert ex == qd and all(p not in r for p, r in zip(qpos, ex))


def test_transforms_and_storage(tmp_path):
    p = tmp_path / "a.jpg"
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 96, 3), dtype=np.uint8)).save(p)
    im = Image.open(p).convert("RGB")
    assert TRANSFORMS["crop80"](im).size == (76, 51)
    assert TRANSFORMS["resize50"](im).size == (48, 32)
    assert TRANSFORMS["jpeg50"](im).size == (96, 64)
    s = measure_storage([p], embedding_dim=512)
    assert s["bytes_per_embedding"]["fp32"] == 2048 and s["n_images_measured"] == 1


def test_inspect_image_and_invalid(tmp_path):
    p = tmp_path / "b.png"
    Image.new("RGB", (40, 30), (200, 10, 10)).save(p)
    info = inspect_image(p)
    assert (info.width, info.height, info.format) == (40, 30, "PNG") and len(info.sha256) == 64
    assert -(1 << 63) <= info.phash_signed < (1 << 63)
    assert original_key("ab" + "0" * 62, "JPEG").startswith("ab/") and original_key("ab" * 32, "JPEG").endswith(".jpg")
    bad = tmp_path / "c.jpg"
    bad.write_bytes(b"no soy una imagen")
    try:
        inspect_image(bad)
        assert False
    except InvalidImage:
        pass


class FakeEncoder:
    """Encoder determinista: la imagen y su caption comparten vector (sin red ni GPU)."""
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


def test_f1_pipeline_end_to_end(tmp_path, monkeypatch):
    import json
    import yaml
    root = tmp_path / "coco"
    (root / "val2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    n = 30
    rows, caps, insts = [], [], []
    for i in range(1, n + 1):
        name = f"{i:012d}.jpg"
        Image.new("RGB", (64, 48), (i * 7 % 255, 20, 30)).save(root / "val2017" / name)
        rows.append({"file": name, "split": "gallery_test"})
        caps.append({"image_id": i, "caption": f"{i:012d}|a"})
        insts.append({"image_id": i, "category_id": 1 + i % 3})
    (root / "annotations" / "captions_val2017.json").write_text(json.dumps({"annotations": caps}))
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps({"annotations": insts}))
    csv_path = tmp_path / "splits.csv"
    csv_path.write_text("file,sha256,phash,dup_group,split\n" + "\n".join(f"{r['file']},x,0,0,gallery_test" for r in rows))
    cfg = dict(coco_root=str(root), splits_csv=str(csv_path), split="gallery_test", out_dir=str(tmp_path / "out"),
               cache_dir=str(tmp_path / "cache"), qdrant_url=":memory:", seed=1, k=5, n_image_queries=10,
               min_jaccard=0.5, storage_sample=5, encoders=[{"model_name": "x", "pretrained": "y"}])
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["f1", "--config", str(cp)])
    spec = importlib.util.spec_from_file_location("f1", Path(__file__).parents[1] / "experiments" / "f1_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(encoder_factory=lambda s: FakeEncoder())
    summ = json.loads((tmp_path / "out" / "f1_summary.json").read_text())
    m = summ["encoders"]["fake-enc"]["metrics"]
    assert m["text2img"]["recall@5"] == 1.0
    assert "img2img_category" in m and "img2img_jpeg50" in m
    assert (tmp_path / "out" / "f1_fake-enc.json").exists()
