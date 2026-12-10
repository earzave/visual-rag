# VisualRAG

Proyecto de investigación y desarrollo: búsqueda visual y compresión inteligente de imágenes

Versión 2.0 · Documento de proyecto implementable · Diciembre 2026

## 1. Resumen ejecutivo

VisualRAG es un laboratorio experimental para investigar si una misma representación visual discreta (códigos de un diccionario o codebook) puede servir a la vez para **buscar imágenes por contenido** y para **almacenarlas y reconstruirlas** con pérdida controlada.

Hoy los sistemas de búsqueda visual guardan por separado las imágenes (originales o comprimidas), los embeddings para búsqueda semántica y los índices con sus metadatos. VisualRAG estudia si una estructura de códigos compartida puede reducir el costo total de almacenamiento sin degradar de forma inaceptable ni la precisión de búsqueda ni la calidad de reconstrucción.

El entregable es un **benchmark reproducible y un prototipo funcional** (pipeline de investigación en Python más una API en NestJS) que permita responder con datos si la idea aporta ventajas reales frente a los enfoques convencionales. Un resultado negativo bien medido también es un resultado válido del proyecto.

## 2. Contexto y estado del arte

### 2.1 Tres corrientes que este proyecto cruza

1. **Búsqueda semántica de imágenes.** Modelos como CLIP y SigLIP alinean texto e imagen en un mismo espacio; DINOv2 aporta features visuales globales y por parche. Los índices vectoriales (FAISS, Qdrant) suelen aplicar Product Quantization para reducir memoria.
2. **Compresión neuronal de imágenes.** Modelos de tipo autoencoder con entropy models e hyperpriors (disponibles en CompressAI) y enfoques basados en VQ-VAE superan a los códecs clásicos en ciertos regímenes de calidad perceptual.
3. **Tokenizers visuales unificados.** Una línea muy activa en modelos multimodales intenta que un único tokenizer discreto capture semántica (para comprender) y textura (para generar o reconstruir).

### 2.2 Antecedentes cercanos (búsqueda preliminar)

- **SemHiTok** (ICLR 2026): codebook jerárquico guiado por semántica; cada código semántico tiene un subcodebook de textura. Es el antecedente más cercano a la idea de compartir estructura entre semántica y píxeles.
- **UniTok**: cuantización multi-codebook; sostiene que reconstrucción y supervisión semántica no entran en conflicto por sí mismas, sino que el cuello de botella es la capacidad del espacio discreto.
- **VQRAE** y **AToken**: tokenizers unificados que producen representaciones discretas útiles para reconstrucción y comprensión.
- **FQGAN**: usa varios codebooks con product quantization, donde cada uno codifica un tipo de feature (píxel, CLIP, DINO).
- **Compressible and Searchable** (Luo, 2024): sistema de recuperación multimodal con compresión neuronal; analiza la relación entre compresibilidad y buscabilidad. Un hallazgo relevante: buscar directamente con los features del compresor da muy pocos resultados relevantes, por lo que necesitaron un adaptador hacia CLIP.
- **M-AdaCode** (compresión neuronal con representación visual dispersa): codebooks base dependientes de la clase semántica combinados con mapas de pesos por imagen.
- **Compresión orientada a reconocimiento**: ajuste de la cuantización según la respuesta de redes de reconocimiento, cercano a la compresión semántica adaptativa de la Fase 5.

La mayoría de estos trabajos apuntan a generación y comprensión en modelos multimodales y se evalúan con métricas como rFID o precisión en benchmarks. **Menos frecuente** es evaluar el sistema completo como un problema de almacenamiento y recuperación: bytes por imagen con el codebook amortizado, recall de búsqueda tras comprimir y comparación contra el baseline convencional (originales más embeddings).

### 2.3 Posicionamiento y observaciones de diseño

- **Dónde está el espacio de contribución:** (a) medir el costo total de almacenamiento y las curvas tamaño/calidad/búsqueda de punta a punta; (b) usar los mismos códigos como índice de búsqueda y como formato de almacenamiento; (c) búsqueda por regiones sobre códigos comprimidos; (d) un benchmark honesto y reproducible.
- **Observación de costos que condiciona el diseño:** un embedding global (por ejemplo 512 dimensiones en FP32) ocupa unos 2 KB, mientras que una imagen JPEG de COCO ocupa del orden de cientos de KB. Comprimir solo el embedding global casi no cambia el almacenamiento total. El ahorro potencial real está en las **features locales por parche** (decenas a cientos de miles de bytes por imagen si se guardan sin comprimir) y en la **imagen misma**. Por eso la Fase 4 es el corazón del proyecto.
- **Riesgo conocido:** una representación entrenada solo para reconstruir tiende a ser pobre para búsqueda, y viceversa. La hipótesis se plantea como falsable.
- **Pendiente:** esta revisión fue preliminar. La Fase 0 incluye una revisión de literatura más completa antes de afirmar novedad en cualquier informe.

## 3. Problema y oportunidad

Un sistema típico mantiene tres copias de información relacionada: la imagen, sus embeddings (globales y, a veces, locales) y los índices y metadatos. Comprimir una imagen puede eliminar detalles que importan para reconocer objetos o regiones, y conservar la buscabilidad es un objetivo distinto del de minimizar el tamaño del archivo.

La oportunidad es diseñar la representación considerando ambos objetivos desde el principio y cuantificar, con un protocolo riguroso, cuánto se gana y cuánto se pierde.

## 4. Preguntas de investigación e hipótesis

**H1 (embeddings).** Un embedding global cuantizado (FP16, INT8, PQ) mantiene un Recall@10 cercano al baseline con una fracción del tamaño. *Se refuta si* el Recall@10 cae más de un 5 % relativo con compresiones razonables.

**H2 (features locales).** Las features por parche de un modelo preentrenado, cuantizadas con VQ o RVQ sobre un codebook compartido, conservan información suficiente para reconstruir la imagen con calidad perceptual aceptable. *Se refuta si* la calidad (LPIPS, SSIM) queda sistemáticamente por debajo de un códec convencional al mismo tamaño.

**H3 (representación compartida).** Una única estructura de códigos (por ejemplo, jerárquica al estilo semántica→textura) permite buscar y reconstruir con menor costo total que mantener representaciones independientes. *Se refuta si* los bytes totales por imagen (códigos más índices más codebook amortizado) no mejoran frente al baseline separado con calidad de búsqueda y de reconstrucción equivalentes.

**H4 (adaptatividad).** Asignar más bits a regiones relevantes mejora el compromiso tamaño/calidad/búsqueda frente a una compresión uniforme. *Se refuta si* la mejora es menor que la variabilidad entre corridas.

## 5. Objetivos y no-objetivos

### Objetivo general

Desarrollar y evaluar una arquitectura experimental que integre búsqueda visual y compresión de imágenes, midiendo el equilibrio entre almacenamiento, calidad de reconstrucción y precisión de recuperación.

### Objetivos específicos

- Implementar búsqueda por texto, por imagen de referencia y por región.
- Obtener representaciones globales y locales con modelos preentrenados.
- Comparar técnicas de cuantización (FP16, INT8, PQ, VQ, RVQ).
- Evaluar compresión de imágenes con códecs convencionales y neuronales.
- Entrenar y evaluar diccionarios visuales compartidos, contabilizando su costo.
- Evaluar compresión adaptativa según relevancia de regiones.
- Exponer las operaciones mediante una API y automatizar un benchmark reproducible.

### No-objetivos de la primera versión

- No es un producto de producción ni se optimiza para escala de millones de imágenes.
- No se entrena desde cero un modelo propio de gran tamaño; se parte de modelos preentrenados y modelos pequeños de compresión.
- No se compite con códecs comerciales en velocidad de codificación.

## 6. Alcance y entregables

**Alcance inicial:** una galería de aproximadamente 10.000 imágenes de COCO, búsqueda por texto e imagen, embeddings globales y luego locales, comparación de métodos de cuantización, compresión y reconstrucción experimental y un benchmark reproducible.

**Entregables:**

1. Repositorio con el pipeline de investigación (Python) y la API (NestJS), levantable con un solo comando de Docker Compose.
2. Configuraciones versionadas de cada experimento y resultados en formato legible por máquina.
3. Reporte comparativo con curvas de compromiso tamaño / calidad visual / precisión de búsqueda.
4. Registro de decisiones de diseño (ADR) y lista de limitaciones.
5. Un informe final con la respuesta a H1–H4 y la recomendación de continuar, pivotar o cerrar.

## 7. Arquitectura

### 7.1 Componentes

- **Servicio de investigación e inferencia (Python, FastAPI):** extracción de embeddings, cuantización, codecs, reconstrucción y evaluación. Es donde vive PyTorch.
- **API de integración (NestJS):** administración, consulta y orquestación. Llama al servicio de Python por HTTP; no ejecuta modelos.
- **Qdrant:** embeddings globales y, cuando corresponda, vectores de regiones, con payload de metadatos.
- **PostgreSQL:** catálogo de imágenes, modelos, codebooks, experimentos, corridas y métricas.
- **MinIO:** originales, archivos comprimidos y artefactos (codebooks, checkpoints).
- **Docker Compose:** orquestación local reproducible de todos los servicios.

### 7.2 Flujos principales

1. **Ingesta:** validar y normalizar la imagen, calcular hashes (exacto y perceptual) para detectar duplicados, guardar el original en MinIO, extraer embeddings global y local, registrar todo en PostgreSQL con versión de modelo.
2. **Compresión:** cuantizar embeddings, codificar la imagen con el método bajo prueba, guardar códigos y referencia al codebook usado.
3. **Búsqueda:** codificar la consulta (texto o imagen), buscar en Qdrant, devolver ids ordenados por similitud, con opción de recuperar original o reconstrucción.
4. **Reconstrucción:** leer los códigos, decodificar con el codebook referenciado y devolver la imagen más las métricas contra el original cuando existe.

### 7.3 Modelo de datos (PostgreSQL, resumen)

- `images`: id, hash exacto, hash perceptual, ancho, alto, formato, ruta del original, split asignado.
- `models`: id, nombre, versión, parámetros relevantes.
- `codebooks`: id, tipo (K-means, VQ, RVQ), tamaño, dimensión, dataset de entrenamiento, ruta del artefacto, semilla.
- `encodings`: image\_id, método, codebook\_id, ruta de los códigos, bytes totales, parámetros.
- `experiments` y `runs`: configuración completa, commit de git, semilla, fecha, estado.
- `metrics`: run\_id, nombre de la métrica, valor, split, imagen opcional.

### 7.4 Colecciones de Qdrant

- `global_<modelo>_<cuantización>`: un punto por imagen.
- `patches_<modelo>`: un punto por región o parche (solo en fases con búsqueda por regiones), con `image_id` y coordenadas en el payload.

## 8. Stack tecnológico y requisitos

| Capa | Tecnología | Uso |
| --- | --- | --- |
| Experimentación | Python 3.11+, PyTorch | entrenamiento e inferencia |
| Embeddings | CLIP o SigLIP, DINOv2 | global y por parche |
| Compresión neuronal | CompressAI | baselines neuronales |
| Cuantización y búsqueda experimental | FAISS, PyTorch | PQ, K-means, RVQ propio |
| Base vectorial | Qdrant | índice de producción del prototipo |
| Metadatos | PostgreSQL | catálogo y resultados |
| Objetos | MinIO | originales y comprimidos |
| API | NestJS | integración y administración |
| Infra | Docker, Docker Compose | reproducibilidad |
| Seguimiento | MLflow o archivos JSON versionados | experimentos |

La selección es inicial y puede cambiar según los resultados.

**Hardware mínimo sugerido:** una GPU con 8 a 12 GB de VRAM alcanza para inferencia de CLIP y DINOv2 y para entrenar un VQ-VAE pequeño; la inferencia de modelos preentrenados de CompressAI puede correr en CPU. Si no hay GPU local, usar una instancia en la nube solo para las Fases 3 a 5. Fijar el hardware real en la Fase 0, porque afecta los tiempos de todas las fases.

## 9. Estructura sugerida del repositorio

```
visualrag/
├── docker-compose.yml
├── docs/
│   ├── PROJECT.md            # este documento
│   └── adr/                  # decisiones de diseño
├── research/                 # Python
│   ├── pyproject.toml
│   ├── configs/              # un YAML por experimento
│   ├── src/visualrag/
│   │   ├── data/             # COCO, splits, deduplicación
│   │   ├── encoders/         # CLIP/SigLIP, DINOv2
│   │   ├── quantization/     # fp16, int8, pq, vq, rvq
│   │   ├── codecs/           # jpeg, webp, compressai, vqvae
│   │   ├── index/            # faiss, qdrant
│   │   ├── eval/             # búsqueda, calidad, eficiencia
│   │   └── service/          # FastAPI
│   ├── experiments/          # scripts por fase
│   └── tests/
├── api/                      # NestJS
├── infra/                    # init de Postgres, buckets de MinIO
└── results/                  # métricas versionadas (JSON/CSV)
```

## 10. Metodología experimental y reproducibilidad

- **Datos:** COCO 2017. Los captions de COCO permiten evaluar texto→imagen (cada caption describe una imagen). Para imagen→imagen se define una relevancia explícita antes de medir, por ejemplo categorías compartidas o versiones transformadas de la misma imagen, y se deja fija durante todo el proyecto.
- **Galería de evaluación:** 10.000 imágenes. Los codebooks y modelos de compresión se **entrenan con imágenes disjuntas** de la galería (el resto de COCO), para que el costo del codebook sea realista y no haya contaminación.
- **Splits:** entrenamiento, validación y prueba fijados por semilla y guardados en disco. Antes de dividir, detectar duplicados y casi duplicados con hash perceptual y mantenerlos en un mismo split.
- **Baseline obligatorio:** originales (o JPEG/WebP) más embeddings FP32 sin comprimir.
- **Una variable por vez** cuando sea posible; las consultas y etiquetas de relevancia no cambian entre métodos.
- **Semillas y repeticiones:** al menos tres semillas para cualquier método entrenado; reportar media y dispersión.
- **Trazabilidad:** cada corrida registra commit, configuración completa, versiones de modelo y dataset, y hash del codebook.
- **Evaluación contra la verdad externa:** las métricas se calculan contra imágenes originales y anotaciones, no solo contra lo que produce el propio sistema.
- **Almacenamiento completo:** siempre se cuentan códigos, índices, metadatos y el codebook amortizado entre las imágenes de la galería.

## 11. Métricas y criterios de éxito

### 11.1 Métricas

- **Búsqueda:** MRR@10, NDCG@10, Recall@10, latencia p50/p95.
- **Compresión y reconstrucción:** compression ratio, bytes por imagen (con codebook amortizado), PSNR, SSIM, LPIPS, tiempos de codificación y decodificación.
- **Eficiencia:** RAM y VRAM, almacenamiento total, tiempo de indexación y de reconstrucción.

### 11.2 Criterios de éxito propuestos

Los umbrales son un punto de partida y se recalibran con los resultados de la Fase 1.

| Hipótesis | Criterio mínimo para considerarla respaldada |
| --- | --- |
| H1 | Recall@10 ≥ 95 % del baseline con al menos 8× menos bytes por embedding |
| H2 | LPIPS y SSIM no peores que un baseline JPEG/WebP al mismo tamaño en bytes |
| H3 | Bytes totales por imagen menores que el baseline separado, con Recall@10 ≥ 95 % del baseline y calidad de reconstrucción no peor que el mejor método de la Fase 3 |
| H4 | Mejora consistente frente a compresión uniforme en las tres semillas |

No se considera exitoso un método que reduzca el tamaño a costa de degradar excesivamente la búsqueda o la reconstrucción. Los resultados se presentan como curvas de compromiso, no como un único número.

## 12. Plan de implementación por fases

Las duraciones son estimaciones orientativas para una persona dedicada parcialmente y dependen del hardware y de los resultados. Cada fase termina con una definición de listo (DoD) verificable.

### Fase 0. Preparación y revisión de literatura (≈ 1–2 semanas)

**Objetivo:** dejar el entorno reproducible y confirmar el posicionamiento.

- F0-T1: crear el monorepo con la estructura de la sección 9 y un `docker-compose.yml` que levante Qdrant, PostgreSQL y MinIO.
- F0-T2: definir el esquema inicial de PostgreSQL (sección 7.3) con migraciones.
- F0-T3: configurar el entorno de Python, linting, tests y seguimiento de experimentos.
- F0-T4: descargar COCO 2017, generar los splits con semilla fija y el reporte de duplicados.
- F0-T5: revisar a fondo SemHiTok, UniTok, VQRAE, FQGAN y Compressible and Searchable; documentar en un ADR qué se reutiliza y qué se evalúa distinto.
- F0-T6: fijar el hardware disponible y estimar tiempos reales.

**DoD:** `docker compose up` levanta los servicios; los splits están versionados; hay un ADR de posicionamiento y un documento con la definición de relevancia para texto→imagen e imagen→imagen.

### Fase 1. Dataset y baseline (≈ 2 semanas)

**Objetivo:** tener un sistema de búsqueda convencional medido.

- F1-T1: pipeline de ingesta (validación, normalización, hashes, metadatos, subida a MinIO).
- F1-T2: extractor de embeddings globales con CLIP o SigLIP (comparar ambos en una corrida corta y elegir uno).
- F1-T3: indexación en Qdrant y búsqueda por texto y por imagen.
- F1-T4: arnés de evaluación (MRR@10, NDCG@10, Recall@10, latencia) con resultados guardados en `results/`.
- F1-T5: medir almacenamiento del baseline: originales, JPEG/WebP y embeddings FP32.

**DoD:** tabla baseline reproducible con un solo comando; los criterios de la sección 11.2 recalibrados con estos números.

### Fase 2. Compresión de embeddings (≈ 1–2 semanas)

**Objetivo:** responder H1.

- F2-T1: comparar FP32, FP16 e INT8 en calidad de búsqueda y tamaño.
- F2-T2: Product Quantization con FAISS, variando número de subvectores y bits.
- F2-T3: probar tamaños de codebook y re-ranking con vectores originales como referencia.
- F2-T4: generar la curva Recall@10 versus bytes por embedding.

**DoD:** reporte con la curva y conclusión explícita sobre H1. **Punto de decisión:** como el embedding global pesa poco frente a la imagen, esta fase informa pero no define el proyecto; se continúa sin importar el resultado.

### Fase 3. Compresión de imágenes (≈ 2–3 semanas)

**Objetivo:** establecer las referencias de compresión.

- F3-T1: baselines JPEG y WebP a varios niveles de calidad.
- F3-T2: modelos preentrenados de CompressAI a varios puntos de calidad, medidos en el mismo conjunto de prueba.
- F3-T3: implementar y entrenar un VQ-VAE pequeño sobre imágenes de entrenamiento (resolución reducida al inicio).
- F3-T4: medir tamaño, PSNR, SSIM, LPIPS y tiempos.
- F3-T5: evaluar si los features del compresor sirven por sí solos para búsqueda (el antecedente indica que no) y registrar el resultado.

**DoD:** curvas tasa-calidad para cada método sobre el mismo conjunto de prueba, con la referencia convencional claramente identificada.

### Fase 4. Diccionario visual compartido (≈ 3–4 semanas) — núcleo del proyecto

**Objetivo:** responder H2 y H3.

- F4-T1: extraer features locales (DINOv2 por parche) del conjunto de entrenamiento y guardarlas en disco.
- F4-T2: entrenar codebooks con K-means y VQ para varios tamaños; luego RVQ con varios niveles.
- F4-T3: entrenar un decodificador que reconstruya la imagen desde los códigos (empezar simple y subir complejidad solo si hace falta).
- F4-T4: probar la variante jerárquica semántica→textura: códigos semánticos (alineados con CLIP) y subcodebooks de textura.
- F4-T5: medir búsqueda sobre los códigos (por ejemplo, embedding reconstruido desde códigos) y calidad de reconstrucción.
- F4-T6: calcular bytes totales por imagen incluyendo el codebook amortizado y comparar con el baseline separado.

**DoD:** comparación completa de H2 y H3 con tres semillas y curvas de compromiso. **Punto de decisión (go / pivot / cerrar):** si ninguna variante mejora el baseline de forma consistente, se documenta el resultado negativo, se analiza por qué y se decide entre ajustar la representación (más capacidad, más niveles) o cerrar con el informe.

### Fase 5. Compresión semántica adaptativa (≈ 2–3 semanas)

**Objetivo:** responder H4.

- F5-T1: definir un mapa de relevancia por región (por atención del modelo, saliencia o segmentación, comparando al menos dos).
- F5-T2: asignación variable de bits o niveles de RVQ por región.
- F5-T3: comparar compresión uniforme versus adaptativa a igual tamaño.
- F5-T4: medir efecto en la reconstrucción y en la búsqueda por regiones.

**DoD:** gráficos comparativos con intervalos entre semillas y conclusión explícita sobre H4.

### Fase 6. Integración y API (≈ 2–3 semanas)

**Objetivo:** exponer lo que funcionó como prototipo usable.

- F6-T1: servicio FastAPI que encapsule el mejor pipeline de cada fase.
- F6-T2: API NestJS con los endpoints de la sección 13, validación de entrada y manejo de errores.
- F6-T3: persistencia de códigos y referencias de codebook; reconstrucción bajo demanda.
- F6-T4: pruebas de integración con Docker Compose y datos de ejemplo.
- F6-T5: ejecución del benchmark comparativo final desde la API o desde un único comando.

**DoD:** desde cero, un comando levanta todo; se puede ingestar, buscar y reconstruir una imagen mediante la API.

### Fase 7. Informe final y decisión (≈ 1 semana)

- F7-T1: consolidar resultados y gráficos.
- F7-T2: responder H1 a H4 con evidencia y limitaciones.
- F7-T3: recomendar continuar (por ejemplo, a mayor escala), pivotar o cerrar.

**Duración total estimada:** entre 14 y 20 semanas para una persona; las Fases 0 a 2 pueden quedar listas en un mes y dan un baseline sólido aunque el proyecto se detenga allí.

## 13. API propuesta (NestJS)

| Método y ruta | Descripción |
| --- | --- |
| `POST /images` | Ingesta de una imagen con extracción de embeddings |
| `GET /images/:id` | Metadatos y referencias del original y de sus versiones comprimidas |
| `GET /images/:id/reconstruct?method=...` | Reconstrucción desde códigos |
| `POST /search/text` | Búsqueda por texto |
| `POST /search/image` | Búsqueda por imagen de referencia |
| `POST /search/region` | Búsqueda por región |
| `GET /experiments/:id/metrics` | Métricas de una corrida |
| `POST /admin/reindex` | Reindexación con otro modelo o cuantización |

## 14. Riesgos y mitigaciones

| Riesgo | Mitigación |
| --- | --- |
| La representación compartida no supera al baseline | Es un resultado válido; documentar, analizar y decidir en el punto de decisión de la Fase 4 |
| Costo oculto del codebook que invalida el ahorro | Contabilizarlo siempre, amortizado sobre la galería, y probar con distintos tamaños de galería |
| Contaminación entre splits por duplicados | Hash perceptual antes de dividir; auditar manualmente una muestra |
| Hardware insuficiente para entrenar | Resolución reducida al inicio, modelos pequeños, GPU en la nube solo para Fases 3–5 |
| Alcance que crece sin control | Cerrar cada fase con su DoD; no avanzar sin reporte de la anterior |
| Resultados no reproducibles | Semillas, configuraciones versionadas, commit y hashes registrados por corrida |
| Afirmar novedad sin respaldo | Revisión de literatura en la Fase 0 y ADR de posicionamiento |

## 15. Decisiones abiertas

1. CLIP versus SigLIP como encoder principal (decidir en la Fase 1 con una corrida corta).
2. Definición exacta de relevancia para imagen→imagen y para búsqueda por regiones (decidir en la Fase 0, antes de medir).
3. Dónde correrá el entrenamiento (local o en la nube).
4. Herramienta de seguimiento de experimentos (MLflow o archivos versionados).
5. Resolución de trabajo para los experimentos de reconstrucción.

## 16. Visión a largo plazo

Si los experimentos respaldan la hipótesis, VisualRAG podría evolucionar hacia un sistema para grandes colecciones de imágenes en el que búsqueda semántica, compresión y reconstrucción compartan una misma estructura de códigos, y hacia un algoritmo propio de representación. La contribución buscada no es almacenar embeddings en una base vectorial ni aplicar un códec existente, sino determinar si una estructura de códigos compartida aporta ventajas medibles para ambas tareas.
