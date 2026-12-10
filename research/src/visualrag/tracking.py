"""Registro de corridas como JSON versionado (ADR 0003): commit, config, semilla, métricas."""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def write_run(out_dir: Path, name: str, config: dict, seed: int, metrics: dict, extra: dict | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "seed": seed,
        "config": config,
        "metrics": metrics,
        **(extra or {}),
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(rec, indent=2, sort_keys=True))
    return path
