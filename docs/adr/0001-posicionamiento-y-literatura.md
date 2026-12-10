# ADR 0001: Posicionamiento y revisión de literatura (F0-T5)
- Estado: propuesto (pendiente de completar la lectura)
- Fecha: 2026-12

## Contexto
La revisión preliminar del documento de proyecto identifica antecedentes cercanos. Antes de afirmar novedad en cualquier informe hay que leerlos a fondo.

## Checklist de lectura
Para cada trabajo completar: qué codifica, qué métricas reporta, ¿mide bytes/imagen con codebook amortizado?, ¿mide recall de búsqueda tras comprimir?, ¿código/pesos disponibles?

| Trabajo | Qué se reutiliza | Qué evaluamos distinto | Leído |
| --- | --- | --- | --- |
| SemHiTok (ICLR 2026) | idea semántica→textura | costo total de almacenamiento y búsqueda | [ ] |
| UniTok | multi-codebook | idem | [ ] |
| VQRAE / AToken | tokenizers unificados | idem | [ ] |
| FQGAN | multi-codebook con PQ | idem | [ ] |
| Compressible and Searchable (Luo, 2024) | evaluación de buscabilidad tras comprimir | codebook compartido vs adaptador a CLIP | [ ] |
| M-AdaCode | codebooks base + pesos por imagen | adaptatividad guiada por relevancia (H4) | [ ] |

## Decisión
(a completar)

## Consecuencias
Redactar afirmaciones de novedad solo sobre lo que esta tabla respalde.
