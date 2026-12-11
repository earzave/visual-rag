.PHONY: benchmark report load-results export-artifacts f5 f4 f4-decoder f3 f2 ingest f1 f1-smoke up down logs psql setup test lint coco splits
up:      ; cp -n .env.example .env || true; docker compose up -d --build
down:    ; docker compose down
logs:    ; docker compose logs -f
psql:    ; docker compose exec postgres psql -U visualrag
setup:   ; cd research && python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
test:    ; cd research && PYTHONPATH=src python -m pytest -q
lint:    ; cd research && ruff check src tests
coco:    ; cd research && python -m visualrag.data.coco --root ../data/coco
splits:  ; cd research && python -m visualrag.data.build_splits --config configs/splits.yaml
ingest:  ; cd research && python -m visualrag.data.ingest
f1:      ; cd research && python experiments/f1_baseline.py --config configs/f1_baseline.yaml
f1-smoke: ; cd research && python experiments/f1_baseline.py --config configs/f1_baseline.yaml --max-images 500
f2:      ; cd research && python experiments/f2_embeddings.py --config configs/f2_embeddings.yaml
f3:      ; cd research && python experiments/f3_compression.py --config configs/f3_compression.yaml
f4:      ; cd research && python experiments/f4_shared_codebook.py --config configs/f4_shared_codebook.yaml
f4-decoder: ; cd research && python experiments/f4_decoder.py --config configs/f4_shared_codebook.yaml
f5:      ; cd research && python experiments/f5_adaptive.py --config configs/f5_adaptive.yaml
benchmark: ; cd research && python experiments/run_all.py
report:  ; cd research && python experiments/f7_report.py
load-results: ; cd research && python scripts/load_results_to_pg.py
export-artifacts: ; cd research && python experiments/export_artifacts.py --method vq_k4096 --decoder
