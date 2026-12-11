# ADR 0006: Servicio de investigación, API y modo demo (Fase 6)
- Estado: aceptado
- Fecha: 2026-12

## Decisiones
1. **Dos procesos:** el servicio Python (FastAPI) ejecuta modelos, códigos y reconstrucción; la API NestJS valida la entrada, orquesta y expone los endpoints de la sección 13. NestJS no ejecuta modelos.
2. **Motor con almacenes inyectables:** `Engine` recibe el encoder, el índice de Qdrant, un almacén de blobs (MinIO) y un catálogo (PostgreSQL). Hay versiones en memoria para tests y demo.
3. **Códigos persistidos empaquetados en bits:** `ceil(log2 K)` bits por columna y parche. El archivo ocupa lo que dice la contabilidad de bytes de la Fase 4 (p. ej. 256 parches × 30 bits = 960 B para RVQ 3×1024).
4. **Región:** cuando hay codec, cada imagen se indexa por ventanas en la colección `patches_<modelo>` y la búsqueda agrega por máximo por imagen. Sin codec, cae a búsqueda global y lo declara (`mode: "global"`).
5. **Modo demo por defecto en Docker Compose:** `VISUALRAG_MODE=demo` usa embeddings triviales (miniaturas proyectadas) para que `docker compose up` funcione sin descargar modelos y pruebe el flujo completo. **La búsqueda por texto del demo no es semántica.** Para medir o usar CLIP real: `VISUALRAG_MODE=real` y, para activar los códigos, exportar artefactos con `experiments/export_artifacts.py` a `artifacts/`.
6. **Seguimiento:** `scripts/load_results_to_pg.py` carga los JSON de `results/` en `experiments/runs/metrics` para `GET /experiments/:id/metrics`.
7. **Migración 002:** permite imágenes ingestadas por la API (sin split ni grupo de duplicados). Postgres la aplica solo al crear el volumen; en un volumen existente hay que correrla a mano.

## Limitaciones
- Sin autenticación ni límites de uso: es un prototipo de investigación, no un producto (no-objetivo de la sección 5).
- Los adaptadores `MinioBlobStore` y `PgCatalog` y los Dockerfiles **no se pudieron ejecutar** donde se desarrolló (sin Docker ni Postgres). Se probaron el motor, la API HTTP y el flujo NestJS → FastAPI → Qdrant con almacenes en memoria.
- El decoder de píxeles de producción (torch) se carga desde `decoder.pt`; sin él, `/reconstruct` responde 501.
