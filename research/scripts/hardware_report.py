"""F0-T6: reporte de hardware y microbenchmarks. Pegar la salida en docs/adr/0002-hardware-y-tiempos.md.

Uso: python scripts/hardware_report.py [--bench]   (--bench requiere el extra `ml`)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import time


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=15).strip()
    except Exception:
        return None


def system_info() -> dict:
    info = {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1),
        "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"]),
    }
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        info["ram_gb"] = None
    return info


def bench() -> dict:
    import numpy as np
    import torch

    out = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        out["gpu"] = torch.cuda.get_device_name(0)
        out["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    import open_clip
    for name, pre in [("ViT-B-32", "laion2b_s34b_b79k"), ("ViT-B-16-SigLIP", "webli")]:
        m, _, _ = open_clip.create_model_and_transforms(name, pretrained=pre, device=dev)
        m.eval()
        x = torch.randn(64, 3, 224, 224, device=dev)
        with torch.no_grad():
            m.encode_image(x)  # warmup
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(3):
                m.encode_image(x)
            if dev == "cuda":
                torch.cuda.synchronize()
        out[f"{name}_img_per_s"] = round(64 * 3 / (time.perf_counter() - t), 1)
    # DINOv2-S/14: bytes de features locales por imagen a 224px: 256 parches x 384 dim
    out["dinov2_s14_local_features_bytes_fp32_224px"] = 256 * 384 * 4
    out["dinov2_s14_local_features_bytes_fp16_224px"] = 256 * 384 * 2
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    res = {"system": system_info()}
    if a.bench:
        res["bench"] = bench()
    print(json.dumps(res, indent=2, ensure_ascii=False))
