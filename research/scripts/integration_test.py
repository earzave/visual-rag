"""Prueba de integración contra la API (NestJS): ingesta, búsqueda y reconstrucción.

Uso: python scripts/integration_test.py --api http://localhost:3000 [--samples ../data/sample]
Sale con código 1 si algo falla. En modo demo la búsqueda por texto no es semántica (solo se
comprueba que responda); la de imagen sí debe devolver la propia imagen primero.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from urllib import error, request


def _multipart(file: Path, fields: dict[str, str] | None = None) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = []
    for k, v in (fields or {}).items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\n'
                 f'Content-Type: image/png\r\n\r\n'.encode() + file.read_bytes() + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def call(method: str, url: str, body: bytes | None = None, ctype: str | None = None):
    req = request.Request(url, data=body, method=method, headers={"Content-Type": ctype} if ctype else {})
    try:
        with request.urlopen(req, timeout=60) as r:
            return r.status, r.headers, r.read()
    except error.HTTPError as e:
        return e.code, e.headers, e.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:3000")
    ap.add_argument("--samples", type=Path, default=Path("../data/sample"))
    a = ap.parse_args()
    files = sorted(a.samples.glob("*.png"))
    if not files:
        print(f"no hay imágenes en {a.samples}; corré scripts/make_sample_data.py")
        return 1
    fails = []

    def check(name: str, ok: bool, extra: str = ""):
        print(("PASS " if ok else "FAIL ") + name + (f" — {extra}" if extra else ""))
        if not ok:
            fails.append(name)

    st, _, _ = call("GET", f"{a.api}/health")
    check("health", st == 200, str(st))
    ids = {}
    for f in files:
        body, ct = _multipart(f)
        st, _, raw = call("POST", f"{a.api}/images", body, ct)
        check(f"ingesta {f.name}", st == 201, str(st))
        if st == 201:
            ids[f.name] = json.loads(raw)["id"]
    body, ct = _multipart(files[0])
    st, _, raw = call("POST", f"{a.api}/images", body, ct)
    check("duplicado detectado", st == 201 and json.loads(raw)["duplicate"] is True)

    probe = files[len(files) // 2]
    body, ct = _multipart(probe, {"k": "3"})
    st, _, raw = call("POST", f"{a.api}/search/image", body, ct)
    hits = json.loads(raw)["hits"] if st == 201 else []
    check("búsqueda por imagen devuelve la propia imagen primero", bool(hits) and hits[0]["id"] == ids[probe.name])
    body, ct = _multipart(probe, {"k": "3"})
    st, _, raw = call("POST", f"{a.api}/search/region", body, ct)
    check("búsqueda por región responde", st == 201 and bool(json.loads(raw)["hits"]))
    st, _, raw = call("POST", f"{a.api}/search/text", json.dumps({"query": "círculo rojo", "k": 3}).encode(), "application/json")
    check("búsqueda por texto responde", st == 201 and "hits" in json.loads(raw))
    st, h, raw = call("GET", f"{a.api}/images/{ids[probe.name]}/reconstruct")
    check("reconstrucción desde códigos", st == 200 and raw[:8] == b"\x89PNG\r\n\x1a\n", f"{st} {h.get('X-Code-Bytes')} B")
    st, _, _ = call("GET", f"{a.api}/images/999999")
    check("imagen inexistente → 404", st == 404)
    print("OK" if not fails else f"FALLAS: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
