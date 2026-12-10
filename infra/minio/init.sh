#!/bin/sh
set -e
mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"
for b in originals compressed artifacts; do
  mc mb --ignore-existing "local/$b"
done
echo "buckets listos: originals, compressed, artifacts"
