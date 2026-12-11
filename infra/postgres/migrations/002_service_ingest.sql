-- Fase 6: imágenes ingestadas por la API no vienen de un split de COCO
ALTER TABLE images ALTER COLUMN split DROP NOT NULL;
ALTER TABLE images ALTER COLUMN dup_group DROP NOT NULL;
ALTER TABLE images ALTER COLUMN dup_group SET DEFAULT 0;
ALTER TABLE images ADD COLUMN IF NOT EXISTS name TEXT;
INSERT INTO schema_migrations(version) VALUES ('002_service_ingest');
