-- 003_diskann.sql  (optional, applied by `pgrag init --diskann`)
--
-- DiskANN index via the pg_diskann extension. pg_diskann ships with
-- Azure Database for PostgreSQL Flexible Server; it is not part of stock
-- Postgres or the pgvector Docker image. On Azure it also has to be
-- allow-listed in the `azure.extensions` server parameter first.
--
-- This block checks for the extension and quietly skips (with a NOTICE)
-- when it is missing or cannot be created, so the same migration runs
-- locally and on Azure.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'pg_diskann') THEN
        RAISE NOTICE 'pg_diskann is not available on this server; skipping DiskANN index';
        RETURN;
    END IF;

    BEGIN
        CREATE EXTENSION IF NOT EXISTS pg_diskann CASCADE;
    EXCEPTION WHEN OTHERS THEN
        RAISE NOTICE 'could not create pg_diskann (%). Is it allow-listed in azure.extensions?', SQLERRM;
        RETURN;
    END;

    EXECUTE 'CREATE INDEX IF NOT EXISTS chunks_embedding_diskann_idx '
            'ON chunks USING diskann (embedding vector_cosine_ops)';
END
$$;
