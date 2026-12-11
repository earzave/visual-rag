# ADR 0005: Diseño de la compresión adaptativa (Fase 5)
- Estado: aceptado (diseño); resultados pendientes de correr con datos reales
- Fecha: 2026-12

## Decisiones
1. **Mecanismo:** RVQ con número variable de niveles por parche. Los parches relevantes usan todos los niveles; los demás, menos. Cada imagen tiene el mismo presupuesto (misma fracción de parches por nivel), así el tamaño por imagen es constante.
2. **Mapas de relevancia comparados (F5-T1):** `distinctiveness` (saliencia desde las propias features), `bbox_oracle` (bounding boxes de COCO; cota superior que usa anotaciones, no desplegable) y `random` (control). Atención de DINOv2 queda pendiente (requiere torch).
3. **Control `random`:** si la asignación aleatoria rinde igual que la informada, la ganancia no viene de la relevancia.
4. **Costo lateral:** el mapa de niveles por parche se transmite y cuenta en los bytes (longitud fija, ceil(log2 L) bits por parche).
5. **Comparación a igual tamaño (F5-T3):** la curva uniforme (1..L niveles) se interpola en los bytes del adaptativo, por semilla.
6. **Métrica primaria de H4:** recall@k de búsqueda por regiones (`region2img`); secundaria, texto→imagen. Criterio: ganancia positiva en todas las semillas y ganancia media mayor que la dispersión entre semillas.
7. **Búsqueda por regiones sobre códigos (F5-T4):** cada imagen se indexa por ventanas de parches (8×8, paso 4), con el mismo mapa ridge global; el puntaje de una imagen es el máximo coseno sobre sus ventanas. Se reporta también la variante con vector global.

## Limitaciones
- El mapa ridge se entrenó con imágenes completas y se aplica a ventanas: aproximación declarada. Un índice real de regiones (colección Qdrant `patches_<modelo>`) queda para la integración.
- El efecto sobre la reconstrucción de píxeles se mide en espacio de features (error dentro y fuera de la región); correr el decoder de la Fase 4 sobre cada variante es trabajo pendiente.
- `bbox_oracle` evalúa la región con las mismas anotaciones que definen las consultas por región: es un techo optimista.
