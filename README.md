# VisualRAG

Laboratorio experimental: ¿puede una misma representación discreta (codebook) servir para **buscar** y para **almacenar/reconstruir** imágenes? Ver `docs/PROJECT.md`.

## Estado
- [x] Fase 0: monorepo, infra, esquema, splits con deduplicación
- [x] F0-T5 revisión de literatura (ADR 0001): hecha sobre abstracts; hallazgos y correcciones al documento
- [ ] F0-T6 hardware (ADR 0002): correr `research/scripts/hardware_report.py --bench` en tu máquina y pegar el resultado
- [x] Fase 1 (código listo, falta correr con COCO real): ingesta, CLIP/SigLIP, Qdrant, arnés de evaluación, almacenamiento
- [x] Fase 2 (código listo, falta correr con datos reales): FP16/INT8/PQ, re-ranking, curva y veredicto H1
- [x] Fase 3 (código listo): JPEG/WebP, CompressAI y VQ-VAE; JPEG/WebP probados, las partes con torch **no se pudieron ejecutar** en el entorno de desarrollo
- [x] Fase 4 (código listo): VQ/RVQ/jerárquico en NumPy+FAISS, búsqueda sobre códigos, bytes con codebook amortizado, decoder de píxeles (ver ADR 0004; el jerárquico aún no usa semántica alineada con CLIP)
- [x] Fase 5 (código listo): RVQ adaptativo por parche con 3 mapas de relevancia (distinctiveness, bbox oracle, random como control), búsqueda por regiones sobre códigos, H4 al mismo tamaño y por semilla
- [ ] Fase 1 DoD: tabla baseline en `results/f1/` y umbrales de la sección 11.2 recalibrados

## Arranque rápido
```bash
make up            # Postgres + Qdrant + MinIO (crea buckets y aplica el esquema)
make setup         # venv de Python + dependencias base
make test          # tests de dedup/splits
make coco          # ~20 GB: train2017 + val2017 + anotaciones
make splits        # results/splits/{splits.csv,duplicates_report.json}
make ingest        # originales -> MinIO, metadatos -> Postgres (galería)
make f1-smoke      # baseline con 500 imágenes (requiere extra ml: pip install -e ".[ml,services]")
make f1            # baseline completo: results/f1/*.json
make f5            # Fase 5: compresión adaptativa y veredicto H4 en results/f5/ (requiere los features cacheados por make f4)
make f4            # Fase 4: codebooks compartidos (results/f4/); luego make f4-decoder (torch) para H2 y H3 completos
make f3            # Fase 3: curvas tasa-calidad en results/f3/ (CompressAI y VQ-VAE requieren extra ml)
make f2            # Fase 2: curva recall vs bytes por embedding + veredicto H1 en results/f2/
```
Consolas: Qdrant http://localhost:6333/dashboard · MinIO http://localhost:9001 · Postgres `make psql`.

## Convenciones
- Un YAML por experimento en `research/configs/`; cada corrida registra commit, semilla y hash del codebook.
- Resultados legibles por máquina en `results/` (versionados). Datos pesados en `data/` (ignorado por git).
- Nunca se mide sobre imágenes usadas para entrenar codebooks (`train_pool` ≠ galería).
