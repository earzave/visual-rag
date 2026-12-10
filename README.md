# VisualRAG

Laboratorio experimental: ¿puede una misma representación discreta (codebook) servir para **buscar** y para **almacenar/reconstruir** imágenes? Ver `docs/PROJECT.md`.

## Estado
- [x] Fase 0 (en curso): monorepo, infra, esquema, splits con deduplicación
- [ ] F0-T5 revisión de literatura (ADR 0001) — manual
- [ ] F0-T6 hardware (ADR 0002) — completar con tu máquina
- [ ] Fase 1: ingesta + baseline CLIP/SigLIP + Qdrant

## Arranque rápido
```bash
make up            # Postgres + Qdrant + MinIO (crea buckets y aplica el esquema)
make setup         # venv de Python + dependencias base
make test          # tests de dedup/splits
make coco          # ~20 GB: train2017 + val2017 + anotaciones
make splits        # results/splits/{splits.csv,duplicates_report.json}
```
Consolas: Qdrant http://localhost:6333/dashboard · MinIO http://localhost:9001 · Postgres `make psql`.

## Convenciones
- Un YAML por experimento en `research/configs/`; cada corrida registra commit, semilla y hash del codebook.
- Resultados legibles por máquina en `results/` (versionados). Datos pesados en `data/` (ignorado por git).
- Nunca se mide sobre imágenes usadas para entrenar codebooks (`train_pool` ≠ galería).
