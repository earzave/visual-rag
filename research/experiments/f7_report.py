"""Fase 7: informe final. Lee results/ y emite results/final_report.md y final_report.json.

No inventa nada: cada hipótesis queda `respaldada`, `no respaldada`, `parcial` o `sin datos` según los
JSON de las fases y los criterios de docs/PROJECT.md. La recomendación es una sugerencia automática
basada en esos estados; el juicio final es de quien lee el informe.
Uso: python experiments/f7_report.py [--results ../results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEPLOYABLE = {"distinctiveness"}  # bbox_oracle usa anotaciones: es un techo, no un método desplegable


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _runs(res: Path, sub: str, prefix: str, exclude: tuple[str, ...] = ()) -> list[dict]:
    out = []
    for f in sorted((res / sub).glob(f"{prefix}*.json")) if (res / sub).exists() else []:
        if any(f.name.startswith(x) for x in exclude) or f.name.endswith("_summary.json"):
            continue
        d = _load(f)
        if d and "metrics" in d:
            out.append(d)
    return out


def h1_status(res: Path) -> dict:
    runs = [r for r in _runs(res, "f2", "f2_") if "h1" in r["metrics"]]
    if not runs:
        return {"status": "sin datos", "evidence": "falta results/f2 (correr la Fase 2)"}
    ok = [(r["name"], r["metrics"]["h1"]) for r in runs if r["metrics"]["h1"]["supported"]]
    if ok:
        name, h = ok[0]
        return {"status": "respaldada", "evidence": f"{name}: cumplen el criterio {h['methods_meeting_criteria']}"}
    best = runs[0]["metrics"]["h1"]["best_at_min_ratio"]
    return {"status": "no respaldada", "evidence": f"ningún método con ≥8× mantiene ≥95 % del recall; mejor: {best}"}


def h2_h3_status(res: Path) -> tuple[dict, dict]:
    dec = [r for r in _runs(res, "f4", "f4_decoder_") if "results" in r["metrics"]]
    f4 = [r for r in _runs(res, "f4", "f4_", exclude=("f4_decoder",)) if "methods" in r["metrics"]]
    if dec:
        results = [x for r in dec for x in r["metrics"]["results"]]
        h2_ok = [x["method"] for x in results if x["h2"].get("supported")]
        h3_ok = [x["method"] for x in results if x["h3"].get("supported")]
        h2 = ({"status": "respaldada", "evidence": f"no peor que JPEG al mismo tamaño: {h2_ok}"} if h2_ok else
              {"status": "no respaldada", "evidence": f"{len(results)} método(s) con decoder, ninguno iguala a JPEG a 224×224 al mismo tamaño"})
        h3 = ({"status": "respaldada", "evidence": f"menos bytes totales con recall y reconstrucción equivalentes: {h3_ok}"} if h3_ok else
              {"status": "no respaldada", "evidence": "ningún método cumple a la vez bytes, recall ≥95 % y calidad de reconstrucción"})
        return h2, h3
    if f4:
        methods = [m for r in f4 for m in r["metrics"]["methods"]]
        partial = [m["method"] for m in methods if m["h3"]["fewer_bytes"] and m["h3"]["recall_ok"]]
        h2 = {"status": "sin datos", "evidence": "falta f4_decoder (calidad de reconstrucción)"}
        if partial:
            return h2, {"status": "parcial", "evidence": f"bytes y recall OK en {partial}; falta confirmar la reconstrucción"}
        return h2, {"status": "no respaldada", "evidence": "ningún método tiene a la vez menos bytes y recall ≥95 % del baseline: falla antes de medir pixeles"}
    nd = {"status": "sin datos", "evidence": "falta results/f4 (correr la Fase 4)"}
    return nd, dict(nd)


def h4_status(res: Path) -> dict:
    runs = [r for r in _runs(res, "f5", "f5_") if "h4" in r["metrics"]]
    if not runs:
        return {"status": "sin datos", "evidence": "falta results/f5 (correr la Fase 5)"}
    h4 = runs[0]["metrics"]["h4"].get("region2img", {})
    wins, notes = [], []
    for name, v in h4.items():
        rel, frac = name[len("adaptive_"):].rsplit("_", 1)
        control = h4.get(f"adaptive_random_{frac}")
        if rel in DEPLOYABLE and v["supported"]:
            if control is None or v["mean_gain"] > control["mean_gain"]:
                wins.append(name)
            else:
                notes.append(f"{name} no supera al control aleatorio")
    if wins:
        return {"status": "respaldada", "evidence": f"ganancia en todas las semillas y mayor que el control aleatorio: {wins}"}
    return {"status": "no respaldada", "evidence": "; ".join(notes) or "ninguna variante desplegable mejora de forma consistente al uniforme"}


def recommendation(h: dict) -> str:
    s = {k: v["status"] for k, v in h.items()}
    if s["H3"] == "respaldada" and s["H2"] == "respaldada":
        return "Continuar: escalar la galería, subir la capacidad del decoder y validar con un conjunto externo a COCO."
    if s["H3"] in ("sin datos", "parcial") or s["H2"] == "sin datos":
        return "Completar la medición de la Fase 4 (decoder de píxeles) antes de decidir: sin ella H2 y H3 no están resueltas."
    useful = [k for k in ("H1", "H4") if s[k] == "respaldada"]
    if useful:
        return (f"Pivotar: la representación compartida no se sostiene (H3), pero {', '.join(useful)} sí tiene respaldo y puede "
                "aprovecharse por separado. Antes, probar más capacidad (más niveles RVQ, decoder mayor) como pide el punto de decisión de la Fase 4.")
    return "Cerrar con resultado negativo documentado, tras probar más capacidad (punto de decisión de la Fase 4)."


LIMITS = [
    "Los umbrales de la sección 11.2 de PROJECT.md deben recalibrarse con los números reales de la Fase 1 antes de dar por buena una conclusión.",
    "Búsqueda sobre códigos con mapa lineal (ridge) sobre un promedio de parches: pierde información espacial (ADR 0004).",
    "El jerárquico no usa semántica alineada con CLIP a nivel de parche (ADR 0004).",
    "El decoder de píxeles es pequeño: la calidad medida es un piso (ADR 0004).",
    "bbox_oracle de la Fase 5 usa anotaciones: es un techo, no un método desplegable (ADR 0005).",
    "Revisión de literatura sobre abstracts; AToken y compresión orientada a reconocimiento sin verificar (ADR 0001).",
]


def build(res: Path) -> tuple[dict, str]:
    h2, h3 = h2_h3_status(res)
    h = {"H1": h1_status(res), "H2": h2, "H3": h3, "H4": h4_status(res)}
    rec = recommendation(h)
    f1 = _load(res / "f1" / "f1_summary.json")
    commits = sorted({(r["git_commit"], r.get("git_dirty", False)) for sub in ("f1", "f2", "f3", "f4", "f5")
                      for r in _runs(res, sub, "f")})
    lines = ["# VisualRAG — informe final", "",
             "Generado automáticamente por `experiments/f7_report.py` a partir de `results/`.", "",
             "## Veredictos", "", "| hipótesis | estado | evidencia |", "| --- | --- | --- |"]
    for k, v in h.items():
        lines.append(f"| {k} | **{v['status']}** | {v['evidence']} |")
    lines += ["", "## Recomendación (sugerencia automática)", "", rec, ""]
    if f1:
        lines += ["## Baseline (Fase 1)", ""]
        for enc, d in f1["encoders"].items():
            m = d["metrics"]
            lines.append(f"- `{enc}`: texto→imagen recall@10 = {m['text2img']['recall@10']:.3f}, NDCG@10 = {m['text2img']['ndcg@10']:.3f}")
        st = f1["storage"]
        lines.append(f"- Original medio: {st['bytes_per_image_original_mean']:.0f} B; embedding FP32: {st['bytes_per_embedding']['fp32']} B "
                     f"({st['embedding_fraction_of_original_fp32']:.2%} del original)")
        lines.append("")
    lines += ["## Limitaciones", ""] + [f"- {x}" for x in LIMITS]
    lines += ["", "## Reproducibilidad", ""]
    if commits:
        lines += [f"- commit `{c[:10]}`{' (árbol con cambios)' if d else ''}" for c, d in commits]
    else:
        lines.append("- no hay corridas registradas todavía")
    return {"hypotheses": h, "recommendation": rec}, "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("../results"))
    a = ap.parse_args()
    data, md = build(a.results)
    a.results.mkdir(parents=True, exist_ok=True)
    (a.results / "final_report.md").write_text(md)
    (a.results / "final_report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(md)


if __name__ == "__main__":
    main()
