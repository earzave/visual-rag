import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visualrag.quantization.codebooks import RVQ, Hierarchical, VQ, load_model, save_model
from visualrag.service.app import create_app
from visualrag.service.artifacts import load_ridge, save_codec
from visualrag.service.codes_io import pack_codes, packed_size, unpack_codes
from visualrag.service.demo import build_demo_engine


def _png(color, size=(64, 64), block=None) -> bytes:
    im = Image.new("RGB", size, color)
    if block:
        im.paste(block[0], block[1])
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client():
    return TestClient(create_app(build_demo_engine()))


def test_pack_unpack_roundtrip_and_size():
    rng = np.random.default_rng(0)
    for ks in ([1024], [1024, 256], [256, 16, 5], [2]):
        codes = np.stack([rng.integers(0, k, 256) for k in ks], axis=1)
        data = pack_codes(codes, ks)
        assert len(data) == packed_size(256, ks)
        assert (unpack_codes(data, 256, ks) == codes).all()
    assert packed_size(256, [1024, 1024, 1024]) == 960  # 256 parches × 30 bits
    with pytest.raises(ValueError):
        pack_codes(np.array([[300]]), [256])


def test_model_artifacts_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 6)).astype(np.float32)
    for m in (VQ(8).fit(x), RVQ([8, 8]).fit(x), Hierarchical(4, 4).fit(x / np.linalg.norm(x, axis=1, keepdims=True), x)):
        save_model(m, tmp_path / "m.npz")
        m2 = load_model(tmp_path / "m.npz")
        assert type(m2) is type(m)
        if isinstance(m, VQ):
            assert np.allclose(m.decode(m.encode(x)), m2.decode(m2.encode(x)))
    eng = build_demo_engine()
    save_codec(tmp_path / "c", eng.codec.model, eng.codec.ridge)
    r = load_ridge(tmp_path / "c" / "ridge.npz")
    assert np.allclose(r.predict(np.ones((1, 3), dtype=np.float32)), eng.codec.ridge.predict(np.ones((1, 3), dtype=np.float32)))


def test_ingest_dedup_and_metadata(client):
    r = client.post("/images", files={"file": ("a.png", _png((200, 30, 30)), "image/png")})
    assert r.status_code == 201 and r.json()["duplicate"] is False and r.json()["code_bytes"] == packed_size(16, [64])
    iid = r.json()["id"]
    again = client.post("/images", files={"file": ("a2.png", _png((200, 30, 30)), "image/png")}).json()
    assert again["duplicate"] is True and again["id"] == iid
    meta = client.get(f"/images/{iid}").json()
    assert meta["width"] == 64 and meta["codes_key"].startswith("codes/")
    assert client.get(f"/images/{iid}/original").content == _png((200, 30, 30))
    assert client.get("/health").json()["images"] == 1


def test_search_image_text_region_and_reconstruct(client):
    colors = [(220, 20, 20), (20, 220, 20), (20, 20, 220), (230, 230, 20), (20, 230, 230), (128, 128, 128)]
    ids = {}
    for i, c in enumerate(colors):
        # una mancha clara distinta por imagen para que las miniaturas difieran
        ids[i] = client.post("/images", files={"file": (f"{i}.png", _png(c, block=((255, 255, 255), (i * 8, 0, i * 8 + 12, 12))), "image/png")}).json()["id"]
    q = _png(colors[2], block=((255, 255, 255), (16, 0, 28, 12)))
    hits = client.post("/search/image", files={"file": ("q.png", q, "image/png")}, data={"k": 3}).json()["hits"]
    assert hits[0]["id"] == ids[2] and len(hits) == 3
    t = client.post("/search/text", json={"query": "rojo", "k": 2}).json()["hits"]
    assert len(t) == 2
    reg = client.post("/search/region", files={"file": ("r.png", q, "image/png")}, data={"k": 3}).json()
    # el demo usa un mapa ridge tosco: se verifica el funcionamiento de la API (orden y unicidad), no la calidad
    scores = [h["score"] for h in reg["hits"]]
    assert reg["mode"] == "windows" and 1 <= len(reg["hits"]) <= 3
    assert scores == sorted(scores, reverse=True) and len({h["id"] for h in reg["hits"]}) == len(reg["hits"])
    rec = client.get(f"/images/{ids[0]}/reconstruct")
    assert rec.status_code == 200 and rec.headers["content-type"] == "image/png"
    out = Image.open(io.BytesIO(rec.content)).convert("RGB")
    assert out.size == (64, 64)
    # la reconstrucción conserva el color dominante de la imagen
    mean = np.asarray(out, dtype=np.float32).reshape(-1, 3).mean(0)
    assert np.abs(mean - np.array(colors[0])).max() < 70


def test_errors_and_reindex(client):
    assert client.post("/images", files={"file": ("x.png", b"no soy una imagen", "image/png")}).status_code == 400
    assert client.get("/images/999").status_code == 404
    assert client.get("/images/999/reconstruct").status_code == 404
    assert client.get("/images/1/reconstruct?method=otro").status_code == 400
    assert client.post("/search/text", json={"query": "  ", "k": 3}).status_code == 400
    assert client.post("/search/text", json={"query": "x", "k": 0}).status_code == 422
    for c in [(10, 10, 10), (240, 240, 240)]:
        client.post("/images", files={"file": ("n.png", _png(c), "image/png")})
    assert client.post("/admin/reindex").json() == {"reindexed": 2}
    assert client.post("/search/image", files={"file": ("q.png", _png((10, 10, 10)), "image/png")}, data={"k": 1}).json()["hits"][0]["id"] == 1


def test_no_codec_mode():
    c = TestClient(create_app(build_demo_engine(with_codec=False)))
    iid = c.post("/images", files={"file": ("a.png", _png((1, 2, 3)), "image/png")}).json()["id"]
    assert c.get(f"/images/{iid}/reconstruct").status_code == 501
    r = c.post("/search/region", files={"file": ("a.png", _png((1, 2, 3)), "image/png")}, data={"k": 1}).json()
    assert r["mode"] == "global"
