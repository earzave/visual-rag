# ADR 0004: Diseño del diccionario visual compartido (Fase 4)
- Estado: aceptado (diseño); resultados pendientes de correr con datos reales
- Fecha: 2026-12

## Decisiones
1. **Qué se cuantiza:** features de parche de DINOv2-S/14 a 224 px (16×16 parches × 384 dim). Los codebooks se entrenan con `train_pool`, disjunto de la galería.
2. **Métodos:** VQ (k-means), RVQ (niveles residuales) y jerárquico semántica→textura. Todo en NumPy/FAISS para poder correr y testear sin GPU; solo el decoder de píxeles usa torch.
3. **Búsqueda sobre códigos (F4-T5):** el embedding de búsqueda se reconstruye *desde los códigos*: promedio de las features decodificadas de los parches, mapeado a CLIP con una regresión ridge entrenada en `train_pool`. No se guarda un embedding aparte. Se reporta además una cota superior (ridge sobre features sin cuantizar) para separar la pérdida por cuantizar de la pérdida por pooling + mapeo lineal.
4. **Contabilidad de bytes (siempre):** códigos por imagen (longitud fija y, aparte, estimación con entropía) + codebooks en FP16 + matriz ridge + pesos del decoder (FP16), todo amortizado sobre los N de la galería.
5. **Baseline separado:** JPEG recomprimido (q75 por defecto) + embedding FP32.
6. **H2 se mide a 224×224:** la reconstrucción se compara con JPEG/WebP a la misma resolución (`family == jpeg_224` en la Fase 3), no con las imágenes de COCO a resolución original.

## Limitaciones conocidas (declaradas de antemano)
- En el método jerárquico la vista **semántica** es la feature de DINOv2 normalizada (coseno), **no** una feature alineada con CLIP a nivel de parche como pide F4-T4. Cambiar `sem` por features CLIP por parche es una extensión pendiente; hasta entonces, el jerárquico mide la ventaja de la estructura "grueso→fino" y no la de semántica alineada con texto.
- El mapeo a CLIP es lineal sobre un promedio: descarta información espacial. Si H3 falla por recall, el primer sospechoso es el mapeo y no el codebook (la cota superior ayuda a distinguirlo).
- El decoder es pequeño y entrenado con pocas imágenes: la calidad de píxeles es un piso, no un techo. Un H2 refutado con este decoder no refuta la idea con un decoder mayor (la Fase 4 lo contempla como punto de decisión: más capacidad antes de cerrar).
- El código de torch (DINOv2, decoder, VQ-VAE) no se pudo ejecutar en el entorno donde se desarrolló.

## Consecuencias
`f4_shared_codebook.py` produce el veredicto parcial de H3 (bytes y recall); `f4_decoder.py` lo completa con la calidad de reconstrucción y emite el veredicto de H2.
