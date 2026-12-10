# ADR 0002: Hardware disponible y estimación de tiempos (F0-T6)
- Estado: propuesto — completar con mediciones reales

| Ítem | Valor |
| --- | --- |
| GPU / VRAM | |
| CPU / RAM | |
| Disco libre | (COCO completo ≈ 20 GB + features locales) |
| ¿Nube para Fases 3–5? | |

## Mediciones a tomar (≈ 30 min)
- Imágenes/seg de CLIP ViT-B/32 y DINOv2-S/14 con batch 64.
- Tamaño en disco de features locales de DINOv2 por imagen (parches × dim × bytes).
- Tiempo por época de un VQ-VAE pequeño a 128×128.
