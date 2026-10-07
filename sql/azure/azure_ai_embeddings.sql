-- sql/azure/azure_ai_embeddings.sql
--
-- *** AZURE ONLY ***
-- This script uses the `azure_ai` extension, which exists only on
-- Azure Database for PostgreSQL Flexible Server. It will fail on local
-- Postgres / Docker. pgrag never runs it automatically.
--
-- What it gives you: embeddings generated inside the database, by calling
-- your Azure OpenAI deployment from SQL. Handy for backfills and for
-- "embed the query in the same round trip" searches.
--
-- Prerequisites
--   1. `AZURE_AI` (and `VECTOR`) allow-listed in the azure.extensions server
--      parameter (infra/main.bicep does this).
--   2. `pgrag init` already ran, so the chunks table exists.
--   3. An embedding deployment, e.g. text-embedding-3-small. Its output size
--      must match the vector(N) column (1536 by default).
--
-- Run it with psql, passing your values as psql variables, e.g.
--
--   psql "$PGRAG_DSN" \
--     -v endpoint="$AZURE_OPENAI_ENDPOINT" \
--     -v api_key="$AZURE_OPENAI_API_KEY" \
--     -v deployment="text-embedding-3-small" \
--     -f sql/azure/azure_ai_embeddings.sql
--
-- The :'var' syntax makes psql quote the values as literals.
-- Cost note: every row embedded here is a billable Azure OpenAI call.

\set ON_ERROR_STOP on

CREATE EXTENSION IF NOT EXISTS azure_ai;

-- Store endpoint + key in the extension's settings (requires the
-- azure_ai_settings_manager role, which the server admin has).
SELECT azure_ai.set_setting('azure_openai.endpoint', :'endpoint');
SELECT azure_ai.set_setting('azure_openai.subscription_key', :'api_key');

-- Small helper so the deployment name lives in one place.
CREATE TABLE IF NOT EXISTS pgrag_azure_settings (
    key   text PRIMARY KEY,
    value text NOT NULL
);
INSERT INTO pgrag_azure_settings (key, value)
VALUES ('embedding_deployment', :'deployment')
ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;

-- 1) Backfill: embed any chunk that does not have an embedding yet.
--    Run this in batches on big tables (the LIMIT keeps each call short and
--    keeps you under your tokens-per-minute quota). Re-run until 0 rows.
WITH todo AS (
    SELECT id
    FROM chunks
    WHERE embedding IS NULL
    ORDER BY id
    LIMIT 200
)
UPDATE chunks c
SET embedding = azure_openai.create_embeddings(
        (SELECT value FROM pgrag_azure_settings WHERE key = 'embedding_deployment'),
        c.content,
        timeout_ms     => 30000,
        throw_on_error => true,
        max_attempts   => 3,
        retry_delay_ms => 2000
    )::vector
FROM todo
WHERE c.id = todo.id;

-- 2) Hybrid search where the database embeds the query text itself.
--    One round trip from the app: text in, ranked chunks out.
CREATE OR REPLACE FUNCTION pgrag_hybrid_search_text(
    query_text      text,
    match_count     integer DEFAULT 5,
    filter          jsonb   DEFAULT '{}'::jsonb,
    rrf_k           integer DEFAULT 60,
    candidate_count integer DEFAULT 50
)
RETURNS TABLE (
    chunk_id     bigint,
    document_id  bigint,
    content      text,
    metadata     jsonb,
    vector_rank  integer,
    fts_rank     integer,
    score        double precision
)
LANGUAGE sql VOLATILE
AS $$
    SELECT *
    FROM pgrag_hybrid_search(
        query_text,
        azure_openai.create_embeddings(
            (SELECT value FROM pgrag_azure_settings WHERE key = 'embedding_deployment'),
            query_text
        )::vector,
        match_count,
        filter,
        rrf_k,
        candidate_count
    );
$$;

-- Example:
--   SELECT chunk_id, score, left(content, 80)
--   FROM pgrag_hybrid_search_text('how do I stop the server when idle?', 5);
