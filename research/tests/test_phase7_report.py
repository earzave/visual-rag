import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _load(path, name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f7 = _load(ROOT / "experiments" / "f7_report.py", "f7")


def _w(res, sub, name, metrics):
    d = res / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({"name": name, "metrics": metrics, "git_commit": "abc1234567", "git_dirty": False}))


def test_report_without_data_says_sin_datos(tmp_path):
    data, md = f7.build(tmp_path)
    assert all(v["status"] == "sin datos" for v in data["hypotheses"].values())
    assert "Completar la medición" in data["recommendation"] and "no hay corridas" in md


def test_report_negative_h3_and_supported_h1(tmp_path):
    _w(tmp_path, "f2", "f2_clip", {"h1": {"supported": True, "methods_meeting_criteria": ["pq_m64_b8"], "best_at_min_ratio": None}})
    _w(tmp_path, "f4", "f4_dinov2", {"methods": [{"method": "vq_k4096", "h3": {"fewer_bytes": False, "recall_ok": True, "supported": False}}]})
    _w(tmp_path, "f4", "f4_decoder_dinov2", {"results": [{"method": "vq_k4096", "h2": {"supported": False}, "h3": {"supported": False}}]})
    _w(tmp_path, "f5", "f5_dinov2", {"h4": {"region2img": {
        "adaptive_distinctiveness_25-50-25": {"supported": True, "mean_gain": 0.02},
        "adaptive_random_25-50-25": {"supported": True, "mean_gain": 0.03}}}})
    data, md = f7.build(tmp_path)
    h = data["hypotheses"]
    assert h["H1"]["status"] == "respaldada" and h["H2"]["status"] == "no respaldada" and h["H3"]["status"] == "no respaldada"
    assert h["H4"]["status"] == "no respaldada" and "control aleatorio" in h["H4"]["evidence"]
    assert data["recommendation"].startswith("Pivotar") and "H1" in data["recommendation"]
    assert "commit `abc1234567`" in md and "árbol con cambios" not in md


def test_report_h4_beats_control_and_partial_h3(tmp_path):
    _w(tmp_path, "f4", "f4_dinov2", {"methods": [{"method": "rvq_a", "h3": {"fewer_bytes": True, "recall_ok": True, "supported": False}}]})
    _w(tmp_path, "f5", "f5_dinov2", {"h4": {"region2img": {
        "adaptive_distinctiveness_25-50-25": {"supported": True, "mean_gain": 0.05},
        "adaptive_bbox_oracle_25-50-25": {"supported": True, "mean_gain": 0.09},
        "adaptive_random_25-50-25": {"supported": False, "mean_gain": 0.0}}}})
    data, _ = f7.build(tmp_path)
    h = data["hypotheses"]
    assert h["H3"]["status"] == "parcial" and h["H2"]["status"] == "sin datos"
    assert h["H4"]["status"] == "respaldada" and "distinctiveness" in h["H4"]["evidence"]
    assert "Completar" in data["recommendation"]


def test_report_all_supported_recommends_continue(tmp_path):
    _w(tmp_path, "f2", "f2_c", {"h1": {"supported": True, "methods_meeting_criteria": ["x"], "best_at_min_ratio": None}})
    _w(tmp_path, "f4", "f4_decoder_d", {"results": [{"method": "m", "h2": {"supported": True}, "h3": {"supported": True}}]})
    data, _ = f7.build(tmp_path)
    assert data["recommendation"].startswith("Continuar")
