-- 001_schema.sql
-- Core tables for pgrag. Safe to run more than once.
--
-- __DIMS__ is replaced by pgrag with a validated integer (the embedding
-- dimension). It is the only templated value in these files; everything a
-- user types at runtime goes through bind parameters.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS pgrag_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id            bigserial PRIMARY KEY,
    source        text        NOT NULL UNIQUE,
    title         text,
    content_hash  text        NOT NULL,
    metadata      jsonb       NOT NULL DEFAULT '{}'::jsonb,
    ingested_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           bigserial PRIMARY KEY,
    document_id  bigint      NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  integer     NOT NULL,
    content      text        NOT NULL,
    token_count  integer     NOT NULL DEFAULT 0,
    metadata     jsonb       NOT NULL DEFAULT '{}'::jsonb,
    embedding    vector(__DIMS__),
    -- Full-text search column. Postgres keeps it in sync on every write,
    -- so there is no separate indexing pipeline to babysit.
    content_tsv  tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
