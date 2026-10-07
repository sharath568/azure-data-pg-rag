-- 004_hybrid_search.sql
--
-- Hybrid search with Reciprocal Rank Fusion (RRF).
--
--   score(d) = sum over result lists L of  1 / (rrf_k + rank_L(d))
--
-- rank is 1-based. A chunk that shows up in only one list still gets that
-- list's contribution; a chunk in both lists gets both. rrf_k = 60 is the
-- value from the original RRF paper (Cormack, Clarke & Buettcher, 2009).
--
-- Full-text side: the query is turned into an OR of its words
-- ("stop | server | idl"), not the AND that websearch_to_tsquery or
-- plainto_tsquery give you. A natural-language question almost never has
-- every one of its words in a single chunk, so AND would usually return
-- nothing and hybrid would silently become vector-only. ts_rank_cd still
-- ranks chunks that match more of the words higher. The lexemes are already
-- stemmed by plainto_tsquery('english'), so they are re-parsed with the
-- 'simple' config to avoid stemming them twice.
--
-- `filter` is a jsonb object matched with containment (@>), so
-- '{"team": "docs"}' keeps only chunks whose metadata includes that pair.
-- The empty object matches everything.
--
-- The Python reference implementation in src/pgrag/rrf.py computes the same
-- thing and the integration tests check the two agree.

CREATE OR REPLACE FUNCTION pgrag_hybrid_search(
    query_text      text,
    query_embedding vector,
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
LANGUAGE sql STABLE
AS $$
    WITH vec_candidates AS (
        -- ORDER BY distance + LIMIT in its own subquery so the planner can
        -- use the HNSW / DiskANN index.
        SELECT c.id, c.embedding <=> query_embedding AS distance
        FROM chunks c
        WHERE c.metadata @> filter
          AND c.embedding IS NOT NULL
        ORDER BY c.embedding <=> query_embedding
        LIMIT candidate_count
    ),
    vec AS (
        SELECT id, row_number() OVER (ORDER BY distance, id) AS rnk
        FROM vec_candidates
    ),
    fts_candidates AS (
        SELECT c.id, ts_rank_cd(c.content_tsv, q) AS rank_score
        FROM chunks c,
             to_tsquery('simple',
                 replace(plainto_tsquery('english', query_text)::text, ' & ', ' | ')
             ) AS q
        WHERE c.content_tsv @@ q
          AND c.metadata @> filter
        ORDER BY rank_score DESC, c.id
        LIMIT candidate_count
    ),
    fts AS (
        SELECT id, row_number() OVER (ORDER BY rank_score DESC, id) AS rnk
        FROM fts_candidates
    ),
    fused AS (
        SELECT COALESCE(vec.id, fts.id) AS id,
               vec.rnk::integer AS vector_rank,
               fts.rnk::integer AS fts_rank,
               COALESCE(1.0 / (rrf_k + vec.rnk), 0.0)
             + COALESCE(1.0 / (rrf_k + fts.rnk), 0.0) AS score
        FROM vec
        FULL OUTER JOIN fts ON vec.id = fts.id
    )
    SELECT c.id, c.document_id, c.content, c.metadata,
           f.vector_rank, f.fts_rank, f.score::double precision
    FROM fused f
    JOIN chunks c ON c.id = f.id
    ORDER BY f.score DESC, c.id
    LIMIT match_count;
$$;
