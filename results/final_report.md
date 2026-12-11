# VisualRAG — informe final

Generado automáticamente por `experiments/f7_report.py` a partir de `results/`.

## Veredictos

| hipótesis | estado | evidencia |
| --- | --- | --- |
| H1 | **sin datos** | falta results/f2 (correr la Fase 2) |
| H2 | **sin datos** | falta results/f4 (correr la Fase 4) |
| H3 | **sin datos** | falta results/f4 (correr la Fase 4) |
| H4 | **sin datos** | falta results/f5 (correr la Fase 5) |

## Recomendación (sugerencia automática)

Completar la medición de la Fase 4 (decoder de píxeles) antes de decidir: sin ella H2 y H3 no están resueltas.

## Limitaciones

- Los umbrales de la sección 11.2 de PROJECT.md deben recalibrarse con los números reales de la Fase 1 antes de dar por buena una conclusión.
- Búsqueda sobre códigos con mapa lineal (ridge) sobre un promedio de parches: pierde información espacial (ADR 0004).
- El jerárquico no usa semántica alineada con CLIP a nivel de parche (ADR 0004).
- El decoder de píxeles es pequeño: la calidad medida es un piso (ADR 0004).
- bbox_oracle de la Fase 5 usa anotaciones: es un techo, no un método desplegable (ADR 0005).
- Revisión de literatura sobre abstracts; AToken y compresión orientada a reconocimiento sin verificar (ADR 0001).

## Reproducibilidad

- no hay corridas registradas todavía
