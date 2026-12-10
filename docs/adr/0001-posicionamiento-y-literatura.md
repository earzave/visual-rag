# ADR 0001: Posicionamiento y revisión de literatura (F0-T5)
- Estado: aceptado (revisión sobre abstracts y páginas de los papers; lectura completa pendiente para los puntos marcados)
- Fecha: 2026-12-10

## Contexto
El documento de proyecto se apoya en una búsqueda preliminar de antecedentes. Antes de afirmar novedad en cualquier informe hay que contrastar cada afirmación con las fuentes. Esta revisión verificó los abstracts y páginas oficiales de cada trabajo; **no** se leyeron los papers completos ni se corrió su código.

## Hallazgos por trabajo

| Trabajo | Qué hace (verificado) | Qué evalúa | Qué se reutiliza | Qué evaluamos distinto |
| --- | --- | --- | --- | --- |
| **SemHiTok** (ICLR 2026, arXiv 2503.06764) | Tokenizer unificado con codebook semántico preentrenado y un subcodebook de píxeles por cada código semántico; entrenamiento por etapas | rFID a 256×256 y benchmarks de MLLM (comprensión y generación) | La estructura jerárquica semántica→textura (F4-T4) | Bytes por imagen con codebook amortizado, recall de búsqueda tras comprimir, comparación con baseline convencional |
| **UniTok** (NeurIPS 2025, arXiv 2502.20321) | Cuantización multi-codebook: el token se divide en chunks, cada uno con su subcodebook; sostiene que el cuello de botella es la capacidad del espacio discreto y no un conflicto entre pérdidas | rFID 0.38 y 78.6 % de precisión zero-shot en ImageNet | Multi-codebook / PQ como mecanismo de capacidad (F4-T2) | Costo de almacenamiento y recuperación de punta a punta |
| **VQRAE** (arXiv 2511.23386, CVPR 2026) | VQ sobre features de un modelo base preentrenado (p. ej. SigLIP2); produce features **continuas** para comprender y tokens **discretos** para generar/reconstruir | Benchmarks de comprensión, generación y reconstrucción | Idea de cuantizar features de un modelo preentrenado con codebook de alta dimensión (F4-T2) | Ojo: la comprensión usa las features continuas, no los códigos; nuestra hipótesis exige buscar *con los códigos* |
| **FQGAN** (arXiv 2411.16681) | Factorized Quantization: un codebook grande se descompone en subcodebooks independientes, con regularización de desacople y aprendizaje de representaciones con CLIP/DINOv2 | rFID de reconstrucción y generación AR en ImageNet | Subcodebooks factorizados (F4-T2) | No evalúa búsqueda ni bytes de almacenamiento |
| **Compressible and Searchable** (Luo, 2024, arXiv 2404.10234) | Reutiliza las features del encoder de un compresor neuronal también para recuperación, con un adaptador multiescala hacia CLIP | Galería de 5.000 imágenes de COCO val, consultas de Kodak | El planteo de compresión y búsqueda compartidas; el adaptador como baseline (F3-T5) | Códigos discretos con codebook compartido y amortizado, galería de 10.000 y relevancia explícita, texto→imagen |
| **M-AdaCode** (WACV 2024, arXiv 2309.11661) | Compresión con codebooks base dependientes de la clase semántica y mapas de pesos por imagen, con enmascarado para regular el bitrate | Calidad vs. bitrate en JPEG-AI | Idea de asignar bits según contenido (F5) | No evalúa búsqueda |

## Correcciones al documento de proyecto
1. **FQGAN** no es "product quantization con un codebook por tipo de feature (píxel, CLIP, DINO)". Es cuantización factorizada con subcodebooks independientes; CLIP y DINOv2 entran como supervisión de representación y los subcodebooks terminan especializándose en distintos niveles. Corregir la sección 2.2.
2. **VQRAE** mantiene features continuas para comprender; no demuestra comprensión sobre códigos discretos. Corregir la redacción de la sección 2.2 ("tokenizers unificados que producen representaciones discretas útiles para reconstrucción y comprensión").
3. **Compressible and Searchable** es el antecedente **más cercano** a la idea de reutilizar la misma representación para almacenar y buscar. La sección 2.3 lo describe como un trabajo sobre la relación compresibilidad–buscabilidad; hay que reconocerlo como antecedente directo. El abstract confirma el adaptador entre las features del compresor y CLIP; **no pude verificar** el dato cuantitativo de que buscar sin adaptador da muy pocos resultados relevantes (leer el paper antes de repetirlo).

## Pendiente de verificar
- **AToken** y la línea de "compresión orientada a reconocimiento" citados en el documento: no se revisaron en esta pasada.
- Resultados numéricos concretos de cada paper (no se transcriben acá para no citar de memoria).

## Decisión
- No afirmar novedad general. La contribución que el proyecto puede defender, sujeta a lo que midan las Fases 2–5, es: (a) medir de punta a punta bytes por imagen con codebook amortizado, recall de búsqueda tras comprimir y calidad de reconstrucción contra el baseline convencional; (b) búsqueda *sobre los códigos*; (c) búsqueda por regiones y asignación adaptativa de bits sobre códigos; (d) benchmark reproducible.
- Citar a Luo (2024) como antecedente directo y a los demás como base técnica.

## Consecuencias
Las afirmaciones del informe final se redactan solo sobre lo que esta tabla y los experimentos respalden. Completar la lectura de AToken y del paper de Luo antes de la Fase 7.

## Fuentes
- https://arxiv.org/abs/2503.06764
- https://arxiv.org/abs/2502.20321
- https://arxiv.org/abs/2511.23386
- https://arxiv.org/abs/2411.16681
- https://arxiv.org/abs/2404.10234
- https://arxiv.org/abs/2309.11661
