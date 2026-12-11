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


run_all = _load(ROOT / "experiments" / "run_all.py", "run_all")
loader = _load(ROOT / "scripts" / "load_results_to_pg.py", "loader")


def test_run_all_plan():
    cmds = run_all.plan({"f3", "f4_decoder"}, 200)
    names = [c[1] for c in cmds]
    assert "experiments/f3_compression.py" not in names and "experiments/f4_decoder.py" not in names
    assert names[0] == "experiments/f1_baseline.py" and names[-1] == "experiments/f7_report.py"
    assert all("--max-images" in c for c in cmds[:-1])
    assert any("--n-eval" in c for c in run_all.plan(set(), 200) if "f3_compression.py" in c[1])


def test_flatten_metrics_filters_non_numeric():
    flat = dict(loader.flatten_metrics({"a": {"recall@10": 0.5, "ok": True, "s": "x"}, "l": [1, 2], "n": float("nan")}))
    assert flat == {"a.recall@10": 0.5, "l[0]": 1.0, "l[1]": 2.0}
    assert loader.phase_of("f4_decoder_x") == 4 and loader.phase_of("zz") == 0
