"""Almacenes: blobs (MinIO) y catálogo (PostgreSQL), con versiones en memoria para tests y demos."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ImageRecord:
    id: int
    sha256: str
    name: str
    width: int
    height: int
    phash: int
    codes_key: str | None = None
    code_bytes: int | None = None
    extra: dict = field(default_factory=dict)


class BlobStore(Protocol):
    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    def get(self, key: str) -> bytes: ...


class Catalog(Protocol):
    def by_sha(self, sha256: str) -> ImageRecord | None: ...
    def add(self, rec: ImageRecord) -> ImageRecord: ...
    def get(self, image_id: int) -> ImageRecord | None: ...
    def update_codes(self, image_id: int, key: str, nbytes: int) -> None: ...
    def count(self) -> int: ...
    def all_ids(self) -> list[int]: ...


class MemoryBlobStore:
    def __init__(self):
        self.d: dict[str, bytes] = {}

    def put(self, key, data, content_type="application/octet-stream"):
        self.d[key] = data

    def get(self, key):
        return self.d[key]


class MemoryCatalog:
    def __init__(self):
        self.recs: dict[int, ImageRecord] = {}

    def by_sha(self, sha256):
        return next((r for r in self.recs.values() if r.sha256 == sha256), None)

    def add(self, rec):
        rec.id = len(self.recs) + 1
        self.recs[rec.id] = rec
        return rec

    def get(self, image_id):
        return self.recs.get(image_id)

    def update_codes(self, image_id, key, nbytes):
        self.recs[image_id].codes_key, self.recs[image_id].code_bytes = key, nbytes

    def count(self):
        return len(self.recs)

    def all_ids(self):
        return sorted(self.recs)


class MinioBlobStore:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket_originals="originals",
                 bucket_compressed="compressed"):
        from minio import Minio
        self.mc = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=False)
        self.buckets = {"originals": bucket_originals, "codes": bucket_compressed}

    def _split(self, key: str) -> tuple[str, str]:
        head, _, rest = key.partition("/")
        return self.buckets.get(head, self.buckets["originals"]), rest or key

    def put(self, key, data, content_type="application/octet-stream"):
        import io
        bucket, name = self._split(key)
        self.mc.put_object(bucket, name, io.BytesIO(data), len(data), content_type=content_type)

    def get(self, key):
        bucket, name = self._split(key)
        r = self.mc.get_object(bucket, name)
        try:
            return r.read()
        finally:
            r.close()
            r.release_conn()


class PgCatalog:
    """Catálogo sobre la tabla `images` (+ `encodings`). Requiere migración 002 (split opcional, name)."""

    def __init__(self, dsn: str):
        import psycopg
        self.conn = psycopg.connect(dsn, autocommit=True)

    def _row(self, r) -> ImageRecord:
        return ImageRecord(id=r[0], sha256=r[1].strip(), name=r[2] or "", width=r[3], height=r[4], phash=r[5],
                           codes_key=r[6], code_bytes=r[7])

    _SEL = ("SELECT i.id, i.sha256, i.name, i.width, i.height, i.phash, e.codes_key, e.bytes_total "
            "FROM images i LEFT JOIN encodings e ON e.image_id = i.id AND e.method = 'service'")

    def by_sha(self, sha256):
        r = self.conn.execute(self._SEL + " WHERE i.sha256 = %s", (sha256,)).fetchone()
        return self._row(r) if r else None

    def get(self, image_id):
        r = self.conn.execute(self._SEL + " WHERE i.id = %s", (image_id,)).fetchone()
        return self._row(r) if r else None

    def add(self, rec):
        row = self.conn.execute(
            "INSERT INTO images (sha256, phash, width, height, format, original_key, name) "
            "VALUES (%s, %s, %s, %s, 'JPEG', %s, %s) RETURNING id",
            (rec.sha256, rec.phash, rec.width, rec.height, f"originals/{rec.sha256}", rec.name)).fetchone()
        rec.id = row[0]
        return rec

    def update_codes(self, image_id, key, nbytes):
        self.conn.execute(
            "INSERT INTO encodings (image_id, method, codes_key, bytes_total) VALUES (%s, 'service', %s, %s) "
            "ON CONFLICT DO NOTHING", (image_id, key, nbytes))

    def count(self):
        return self.conn.execute("SELECT count(*) FROM images").fetchone()[0]

    def all_ids(self):
        return [r[0] for r in self.conn.execute("SELECT id FROM images ORDER BY id").fetchall()]
