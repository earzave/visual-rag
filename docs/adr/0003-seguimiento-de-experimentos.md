# ADR 0003: Seguimiento de experimentos con JSON versionado
- Estado: aceptado
- Fecha: 2026-12

## Contexto
Decisión abierta #4: MLflow o archivos JSON versionados.

## Decisión
JSON en `results/` escrito por `visualrag.tracking.write_run`: commit, estado sucio del árbol, semilla, configuración completa, métricas. Las tablas `experiments`/`runs`/`metrics` de PostgreSQL quedan para cuando la API (Fase 6) necesite consultarlas.

## Consecuencias
Resultados diffeables en git y sin servicio extra. Si crece el número de corridas se puede migrar a MLflow importando los JSON.
