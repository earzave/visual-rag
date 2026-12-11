"""Punto de entrada: `uvicorn visualrag.service.main:create --factory --host 0.0.0.0 --port 8000`.

VISUALRAG_MODE=demo usa el motor de demo (sin modelos). VISUALRAG_MODE=real cablea CLIP, Qdrant, MinIO y
PostgreSQL; si VISUALRAG_ARTIFACTS apunta a un directorio con codebook.npz y ridge.npz, activa los códigos.
"""
from __future__ import annotations

import os
from pathlib import Path

from .app import create_app


def _build_real():
    from ..encoders.openclip import OpenClipEncoder
    from ..index.qdrant_index import GlobalIndex, collection_name, make_client
    from .artifacts import load_codec
    from .engine import Engine
    from .stores import MinioBlobStore, PgCatalog

    clip = OpenClipEncoder(os.getenv("CLIP_MODEL", "ViT-B-32"), os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k"))
    client = make_client(os.getenv("QDRANT_URL", "http://qdrant:6333"))
    index = GlobalIndex(client, collection_name(clip.name, "fp32"), clip.dim)
    blobs = MinioBlobStore(os.getenv("MINIO_ENDPOINT", "minio:9000"), os.getenv("MINIO_ROOT_USER", "visualrag"),
                           os.getenv("MINIO_ROOT_PASSWORD", "visualrag-secret"))
    dsn = (f"host={os.getenv('POSTGRES_HOST', 'postgres')} port={os.getenv('POSTGRES_PORT', '5432')} "
           f"dbname={os.getenv('POSTGRES_DB', 'visualrag')} user={os.getenv('POSTGRES_USER', 'visualrag')} "
           f"password={os.getenv('POSTGRES_PASSWORD', 'visualrag')}")
    codec = region = None
    art = os.getenv("VISUALRAG_ARTIFACTS")
    if art and (Path(art) / "codebook.npz").exists():
        from ..encoders.dinov2 import Dinov2PatchEncoder
        codec = load_codec(Path(art), Dinov2PatchEncoder(os.getenv("PATCH_MODEL", "facebook/dinov2-small")))
        region = GlobalIndex(client, f"patches_{collection_name(clip.name, 'fp32')[7:]}", clip.dim)
    return Engine(clip, index, blobs, PgCatalog(dsn), codec, region)


def create():
    mode = os.getenv("VISUALRAG_MODE", "real")
    if mode == "demo":
        from .demo import build_demo_engine
        return create_app(build_demo_engine(os.getenv("QDRANT_URL") or ":memory:"))
    return create_app(_build_real())
