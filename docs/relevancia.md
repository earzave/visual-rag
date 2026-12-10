# Definición de relevancia v1 (aceptada para la Fase 1 — decisión abierta #2)

> Ganancia graduada **lineal** en NDCG. Recall@10 se reporta estándar y además `recall_capped@10` (dividido por min(#relevantes, 10)) y `hit@10`, porque en consultas por categorías hay muchos relevantes.

Se fija **antes de medir** y no cambia durante el proyecto.

## Texto → imagen
Consulta = un caption de COCO. Relevante = la imagen a la que pertenece ese caption (relevancia binaria, 1 relevante por consulta). Se usan los 5 captions por imagen como 5 consultas. Métricas: Recall@10, MRR@10, NDCG@10.

## Imagen → imagen
Dos niveles complementarios:
1. **Versiones transformadas**: consulta = una transformación determinista de la imagen (recorte central 80 %, resize 0.5×, JPEG q=50); relevante = la imagen original. Mide robustez a compresión/transformación.
2. **Semántica por categorías**: relevancia graduada = Jaccard entre los conjuntos de categorías COCO (instances) de consulta y candidato; relevante si Jaccard ≥ 0.5 (gana 1.0 / 0.5–0.99 para NDCG). Se excluye la propia imagen consulta.

## Región → imagen (Fase 4/5)
Consulta = recorte de un bounding box de COCO con área ≥ 2 % de la imagen. Relevante = imágenes que contienen al menos una instancia de la misma categoría con área ≥ 2 %, excluyendo la imagen de origen.

## Notas
- Las consultas se generan con semilla fija y se guardan en `results/queries/`.
- Todas las consultas salen de `gallery_test`; `gallery_val` se usa solo para ajustar hiperparámetros.
