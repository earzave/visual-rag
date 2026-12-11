"""API HTTP del servicio de investigación e inferencia (FastAPI). La consume la API NestJS."""
from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from .engine import CodecUnavailable, Engine, InvalidInput


class TextQuery(BaseModel):
    query: str
    k: int = Field(10, ge=1, le=100)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="VisualRAG research service", version="0.1.0")

    def guard(fn):
        try:
            return fn()
        except InvalidInput as e:
            raise HTTPException(400, str(e)) from e
        except CodecUnavailable as e:
            raise HTTPException(501, str(e)) from e
        except KeyError as e:
            raise HTTPException(404, "imagen no encontrada o sin códigos") from e

    @app.get("/health")
    def health():
        return {"status": "ok", "images": engine.catalog.count(), "codec": engine.codec is not None,
                "region_index": engine.region_index is not None}

    @app.post("/images", status_code=201)
    async def ingest(file: UploadFile = File(...)):
        data = await file.read()
        rec, created = guard(lambda: engine.ingest(data, file.filename or "upload"))
        return {"id": rec.id, "sha256": rec.sha256, "name": rec.name, "width": rec.width, "height": rec.height,
                "duplicate": not created, "code_bytes": rec.code_bytes}

    @app.get("/images/{image_id}")
    def get_image(image_id: int):
        rec = engine.catalog.get(image_id)
        if rec is None:
            raise HTTPException(404, "imagen no encontrada")
        return {"id": rec.id, "sha256": rec.sha256, "name": rec.name, "width": rec.width, "height": rec.height,
                "original_key": f"originals/{rec.sha256}", "codes_key": rec.codes_key, "code_bytes": rec.code_bytes}

    @app.get("/images/{image_id}/original")
    def original(image_id: int):
        rec = engine.catalog.get(image_id)
        if rec is None:
            raise HTTPException(404, "imagen no encontrada")
        return Response(engine.blobs.get(f"originals/{rec.sha256}"), media_type="application/octet-stream")

    @app.get("/images/{image_id}/reconstruct")
    def reconstruct(image_id: int, method: str = "codes"):
        if method != "codes":
            raise HTTPException(400, "método no soportado (solo 'codes')")
        png, info = guard(lambda: engine.reconstruct(image_id))
        return Response(png, media_type="image/png", headers={"X-Code-Bytes": str(info["code_bytes"])})

    @app.post("/search/text")
    def search_text(q: TextQuery):
        return {"hits": guard(lambda: engine.search_text(q.query, q.k))}

    @app.post("/search/image")
    async def search_image(file: UploadFile = File(...), k: int = Form(10)):
        data = await file.read()
        return {"hits": guard(lambda: engine.search_image(data, max(1, min(k, 100))))}

    @app.post("/search/region")
    async def search_region(file: UploadFile = File(...), k: int = Form(10)):
        data = await file.read()
        return guard(lambda: engine.search_region(data, max(1, min(k, 100))))

    @app.post("/admin/reindex")
    def reindex():
        return {"reindexed": guard(engine.reindex)}

    return app
