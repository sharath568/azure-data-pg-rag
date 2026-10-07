-- 002_indexes.sql
-- HNSW for approximate nearest neighbour search on cosine distance,
-- GIN for full-text search, GIN for metadata containment filters.
--
-- m / ef_construction are the pgvector defaults written out explicitly so
-- you can see what you are tuning. Note: HNSW on the `vector` type supports
-- up to 2000 dimensions. For bigger embeddings use halfvec instead.

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS chunks_content_tsv_idx
    ON chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS chunks_metadata_idx
    ON chunks USING gin (metadata jsonb_path_ops);
