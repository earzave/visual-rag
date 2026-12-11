"""Colección Qdrant `global_<modelo>_<cuantización>`: un punto por imagen (sección 7.4)."""
from __future__ import annotations

import re
import time
from collections.abc import Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


def collection_name(model: str, quantization: str = "fp32") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    return f"global_{slug}_{quantization}"


def make_client(url: str | None) -> QdrantClient:
    """`url` None o ':memory:' => modo local en memoria (tests y pruebas rápidas)."""
    if not url or url == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=url)


class GlobalIndex:
    def __init__(self, client: QdrantClient, name: str, dim: int):
        self.client, self.name, self.dim = client, name, dim

    def recreate(self) -> None:
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        self.client.create_collection(
            self.name, vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE)
        )

    def upsert(self, ids: Sequence[int], vectors: np.ndarray, payloads: Sequence[dict],
               batch: int = 512) -> None:
        for s in range(0, len(ids), batch):
            pts = [
                PointStruct(id=int(ids[i]), vector=vectors[i].tolist(), payload=payloads[i])
                for i in range(s, min(s + batch, len(ids)))
            ]
            self.client.upsert(self.name, points=pts, wait=True)

    def search(self, vector: np.ndarray, k: int = 10, exclude: int | None = None) -> list[int]:
        limit = k + 1 if exclude is not None else k
        res = self.client.query_points(self.name, query=vector.tolist(), limit=limit).points
        ids = [int(p.id) for p in res if exclude is None or int(p.id) != exclude]
        return ids[:k]

    def search_scored(self, vector: np.ndarray, limit: int = 10) -> list[tuple[int, float, dict]]:
        res = self.client.query_points(self.name, query=vector.tolist(), limit=limit, with_payload=True).points
        return [(int(p.id), float(p.score), dict(p.payload or {})) for p in res]

    def ensure(self) -> None:
        if not self.client.collection_exists(self.name):
            self.client.create_collection(
                self.name, vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE))

    def search_many(self, vectors: np.ndarray, k: int = 10,
                    exclude: Sequence[int | None] | None = None) -> tuple[list[list[int]], list[float]]:
        rankings, lat = [], []
        for i, v in enumerate(vectors):
            t0 = time.perf_counter()
            rankings.append(self.search(v, k, None if exclude is None else exclude[i]))
            lat.append(time.perf_counter() - t0)
        return rankings, lat
