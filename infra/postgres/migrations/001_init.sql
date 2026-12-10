-- VisualRAG: esquema inicial (sección 7.3 del documento de proyecto)
CREATE TABLE schema_migrations (
  version     TEXT PRIMARY KEY,
  applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TYPE split_name AS ENUM ('train_pool', 'gallery_val', 'gallery_test');

CREATE TABLE images (
  id            BIGSERIAL PRIMARY KEY,
  coco_id       BIGINT UNIQUE,
  sha256        CHAR(64) NOT NULL UNIQUE,
  phash         BIGINT NOT NULL,               -- hash perceptual de 64 bits (con signo)
  dup_group     BIGINT NOT NULL,               -- grupo de casi-duplicados (mismo split)
  width         INT NOT NULL,
  height        INT NOT NULL,
  format        TEXT NOT NULL,
  original_key  TEXT NOT NULL,                 -- ruta en MinIO (bucket originals)
  split         split_name NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX images_split_idx ON images(split);
CREATE INDEX images_dup_group_idx ON images(dup_group);

CREATE TABLE models (
  id          SERIAL PRIMARY KEY,
  name        TEXT NOT NULL,
  version     TEXT NOT NULL,
  params      JSONB NOT NULL DEFAULT '{}',
  UNIQUE (name, version)
);

CREATE TABLE codebooks (
  id             SERIAL PRIMARY KEY,
  kind           TEXT NOT NULL CHECK (kind IN ('kmeans', 'vq', 'rvq', 'pq')),
  size           INT NOT NULL,
  dim            INT NOT NULL,
  levels         INT NOT NULL DEFAULT 1,
  train_dataset  TEXT NOT NULL,
  artifact_key   TEXT NOT NULL,
  artifact_sha256 CHAR(64),
  seed           INT NOT NULL,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE encodings (
  id            BIGSERIAL PRIMARY KEY,
  image_id      BIGINT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  method        TEXT NOT NULL,
  codebook_id   INT REFERENCES codebooks(id),
  codes_key     TEXT NOT NULL,
  bytes_total   INT NOT NULL,
  params        JSONB NOT NULL DEFAULT '{}',
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (image_id, method, codebook_id, params)
);

CREATE TABLE experiments (
  id          SERIAL PRIMARY KEY,
  name        TEXT NOT NULL UNIQUE,
  phase       INT NOT NULL,
  hypothesis  TEXT,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE runs (
  id             BIGSERIAL PRIMARY KEY,
  experiment_id  INT NOT NULL REFERENCES experiments(id),
  config         JSONB NOT NULL,
  git_commit     TEXT NOT NULL,
  seed           INT NOT NULL,
  codebook_hash  CHAR(64),
  status         TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running','done','failed')),
  started_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at    TIMESTAMPTZ
);

CREATE TABLE metrics (
  id        BIGSERIAL PRIMARY KEY,
  run_id    BIGINT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  name      TEXT NOT NULL,
  value     DOUBLE PRECISION NOT NULL,
  split     split_name,
  image_id  BIGINT REFERENCES images(id)
);
CREATE INDEX metrics_run_idx ON metrics(run_id, name);

INSERT INTO schema_migrations(version) VALUES ('001_init');
