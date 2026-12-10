# ADR 0002: Hardware disponible y estimación de tiempos (F0-T6)
- Estado: **pendiente de datos reales** — requiere correr el script en la máquina de trabajo

## Cómo completarlo
```bash
cd research
pip install -e ".[ml,dev]" psutil
python scripts/hardware_report.py --bench > ../results/hardware.json
```
Pegar el resultado en la tabla de abajo.

| Ítem | Valor |
| --- | --- |
| GPU / VRAM | |
| CPU / RAM | |
| Disco libre | (COCO completo ≈ 20 GB + features locales) |
| CLIP ViT-B/32, img/s | |
| SigLIP ViT-B/16, img/s | |
| ¿Nube para Fases 3–5? | |

## Referencia teórica (no medida)
Features locales de DINOv2-S/14 a 224 px: 256 parches × 384 dim → 393 KB por imagen en FP32 y 197 KB en FP16. Es el orden de magnitud que justifica la Fase 4: pesa más que un JPEG típico de COCO.
