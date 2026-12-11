"""F6-T5: benchmark comparativo completo con un solo comando.

Ejecuta las fases en orden (f1 → f5 y, si hay torch, f4_decoder) y genera el informe final.
Uso: python experiments/run_all.py [--max-images 500] [--skip f3,f4_decoder] [--with-torch]
Cada fase usa su YAML en configs/. Si una fase falla se registra y se sigue con las demás.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PIPELINE = [
    ("f1", "experiments/f1_baseline.py", "configs/f1_baseline.yaml", True),
    ("f2", "experiments/f2_embeddings.py", "configs/f2_embeddings.yaml", True),
    ("f3", "experiments/f3_compression.py", "configs/f3_compression.yaml", False),
    ("f4", "experiments/f4_shared_codebook.py", "configs/f4_shared_codebook.yaml", True),
    ("f4_decoder", "experiments/f4_decoder.py", "configs/f4_shared_codebook.yaml", True),
    ("f5", "experiments/f5_adaptive.py", "configs/f5_adaptive.yaml", True),
]


def plan(skip: set[str], max_images: int | None) -> list[list[str]]:
    cmds = []
    for name, script, cfg, takes_max in PIPELINE:
        if name in skip:
            continue
        cmd = [sys.executable, script, "--config", cfg]
        if max_images and takes_max:
            cmd += ["--max-images", str(max_images)]
        elif max_images and name == "f3":
            cmd += ["--n-eval", str(min(max_images, 100))]
        cmds.append(cmd)
    cmds.append([sys.executable, "experiments/f7_report.py"])
    return cmds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=None, help="humo rápido")
    ap.add_argument("--skip", default="", help="fases a omitir, separadas por coma")
    a = ap.parse_args()
    failed = []
    for cmd in plan({s for s in a.skip.split(",") if s}, a.max_images):
        t0 = time.time()
        print(f"\n=== {' '.join(cmd[1:])}", flush=True)
        rc = subprocess.call(cmd, env={**__import__('os').environ, "PYTHONPATH": str(Path("src").resolve())})
        print(f"--- rc={rc} en {time.time() - t0:.0f}s", flush=True)
        if rc:
            failed.append(cmd[1])
    if failed:
        print("\nFases con error:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
