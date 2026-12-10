"""F1-T1: ingesta. Valida, calcula hashes, sube el original a MinIO y registra en PostgreSQL.

Solo escribe en la base lo que viene de results/splits/splits.csv (split y grupo de duplicados
ya asignados en la Fase 0). Es idempotente: sha256 repetido se ignora.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import imagehash
import yaml
from PIL import Image, UnidentifiedImageError

from .coco_meta import image_id_from_name, resolve_image_path

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_PIXELS = 50_000_000


class InvalidImage(ValueError):
    pass


@dataclass
class ImageInfo:
    sha256: str
    phash_signed: int  # BIGINT con signo (PostgreSQL no tiene uint64)
    width: int
    height: int
    format: str
    content_type: str


def _to_signed64(x: int) -> int:
    return x - (1 << 64) if x >= (1 << 63) else x


def inspect_image(path: Path) -> ImageInfo:
    data = path.read_bytes()
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() deja el objeto inutilizable
            fmt = im.format or ""
            w, h = im.size
            if fmt not in ALLOWED_FORMATS:
                raise InvalidImage(f"formato no permitido: {fmt}")
            if w * h > MAX_PIXELS:
                raise InvalidImage("imagen demasiado grande")
            ph = int(str(imagehash.phash(im.convert("RGB"), hash_size=8)), 16)
    except (UnidentifiedImageError, OSError) as e:
        raise InvalidImage(str(e)) from e
    return ImageInfo(hashlib.sha256(data).hexdigest(), _to_signed64(ph), w, h, fmt,
                     Image.MIME.get(fmt, "application/octet-stream"))


def original_key(sha256: str, fmt: str) -> str:
    return f"{sha256[:2]}/{sha256}.{fmt.lower().replace('jpeg', 'jpg')}"


INSERT_SQL = """
INSERT INTO images (coco_id, sha256, phash, dup_group, width, height, format, original_key, split)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::split_name)
ON CONFLICT (sha256) DO NOTHING
"""


def ingest_rows(rows: list[dict], coco_root: Path, minio_client, conn, bucket: str = "originals") -> dict:
    stats = {"inserted": 0, "skipped": 0, "invalid": 0}
    with conn.cursor() as cur:
        for r in rows:
            path = resolve_image_path(coco_root, r["file"])
            try:
                info = inspect_image(path)
            except InvalidImage as e:
                print(f"inválida {r['file']}: {e}")
                stats["invalid"] += 1
                continue
            key = original_key(info.sha256, info.format)
            minio_client.fput_object(bucket, key, str(path), content_type=info.content_type)
            cur.execute(INSERT_SQL, (image_id_from_name(r["file"]), info.sha256, info.phash_signed,
                                     int(r["dup_group"]), info.width, info.height, info.format,
                                     key, r["split"]))
            stats["inserted" if cur.rowcount else "skipped"] += 1
        conn.commit()
    return stats


def main() -> None:
    from minio import Minio
    import psycopg

    p = argparse.ArgumentParser(description="Ingesta de imágenes (F1-T1)")
    p.add_argument("--config", type=Path, default=Path("configs/splits.yaml"))
    p.add_argument("--splits", nargs="+", default=["gallery_val", "gallery_test"])
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root = Path(cfg["coco_root"])
    with open(Path(cfg["out_dir"]) / "splits.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in args.splits]
    if args.limit:
        rows = rows[: args.limit]

    mc = Minio(os.getenv("MINIO_ENDPOINT", "localhost:9000"),
               access_key=os.getenv("MINIO_ROOT_USER", "visualrag"),
               secret_key=os.getenv("MINIO_ROOT_PASSWORD", "visualrag-secret"), secure=False)
    dsn = (f"host={os.getenv('POSTGRES_HOST', 'localhost')} port={os.getenv('POSTGRES_PORT', '5432')} "
           f"dbname={os.getenv('POSTGRES_DB', 'visualrag')} user={os.getenv('POSTGRES_USER', 'visualrag')} "
           f"password={os.getenv('POSTGRES_PASSWORD', 'visualrag')}")
    with psycopg.connect(dsn) as conn:
        print(ingest_rows(rows, root, mc, conn))


if __name__ == "__main__":
    main()
