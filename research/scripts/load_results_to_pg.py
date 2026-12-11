"""Carga results/**/*.json (formato de visualrag.tracking.write_run) en experiments/runs/metrics de
PostgreSQL, para que GET /experiments/:id/metrics de la API los sirva.

Uso: python scripts/load_results_to_pg.py [--results ../results] (variables POSTGRES_* como en .env)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

PHASE_BY_PREFIX = {"f1": 1, "f2": 2, "f3": 3, "f4": 4, "f5": 5}


def flatten_metrics(obj, prefix: str = "") -> list[tuple[str, float]]:
    """Aplana diccionarios/listas anidados a (nombre, valor) con solo números finitos."""
    out: list[tuple[str, float]] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if obj == obj and abs(obj) != float("inf"):
            out.append((prefix, float(obj)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += flatten_metrics(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list) and len(obj) <= 64:
        for i, v in enumerate(obj):
            out += flatten_metrics(v, f"{prefix}[{i}]")
    return out


def phase_of(name: str) -> int:
    return PHASE_BY_PREFIX.get(name[:2], 0)


def main() -> None:
    import psycopg
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("../results"))
    a = ap.parse_args()
    dsn = (f"host={os.getenv('POSTGRES_HOST', 'localhost')} port={os.getenv('POSTGRES_PORT', '5432')} "
           f"dbname={os.getenv('POSTGRES_DB', 'visualrag')} user={os.getenv('POSTGRES_USER', 'visualrag')} "
           f"password={os.getenv('POSTGRES_PASSWORD', 'visualrag')}")
    n_runs = 0
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for f in sorted(a.results.rglob("f*.json")):
            rec = json.loads(f.read_text())
            if not {"name", "metrics", "git_commit"} <= set(rec):
                continue
            cur.execute("INSERT INTO experiments (name, phase) VALUES (%s, %s) "
                        "ON CONFLICT (name) DO UPDATE SET phase = EXCLUDED.phase RETURNING id",
                        (rec["name"], phase_of(rec["name"])))
            exp_id = cur.fetchone()[0]
            cur.execute("INSERT INTO runs (experiment_id, config, git_commit, seed, status, finished_at) "
                        "VALUES (%s, %s::jsonb, %s, %s, 'done', now()) RETURNING id",
                        (exp_id, json.dumps(rec.get("config", {})), rec["git_commit"], int(rec.get("seed", 0))))
            run_id = cur.fetchone()[0]
            rows = [(run_id, name[:200], v) for name, v in flatten_metrics(rec["metrics"])]
            cur.executemany("INSERT INTO metrics (run_id, name, value) VALUES (%s, %s, %s)", rows)
            n_runs += 1
        conn.commit()
    print(f"{n_runs} corridas cargadas")


if __name__ == "__main__":
    main()
