"""Integration tests against a real Postgres + pgvector.

Run with:

    PGRAG_TEST_DSN=postgresql://postgres:postgres@localhost:5432/pgrag_test \\
        pytest -m integration

WARNING: these tests drop and recreate pgrag's tables in that database.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import psycopg
import pytest
from click.testing import CliRunner

from pgrag import bench, db
from pgrag.cli import cli
from pgrag.embeddings import HashEmbedder
from pgrag.ingest import ingest_path
from pgrag.rrf import rrf_fuse

pytestmark = pytest.mark.integration

DSN = os.environ.get("PGRAG_TEST_DSN", "")
DIMS = 256
EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "docs"


def _reset(conn: psycopg.Connection) -> None:
    conn.execute(
        "DROP FUNCTION IF EXISTS "
        "pgrag_hybrid_search(text, vector, integer, jsonb, integer, integer)"
    )
    conn.execute("DROP TABLE IF EXISTS chunks, documents, pgrag_meta, pgrag_bench_items CASCADE")


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    with db.connection(DSN, autocommit=True) as c:
        _reset(c)
        yield c
        _reset(c)


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder(DIMS)


@pytest.fixture
def loaded(conn: psycopg.Connection, embedder: HashEmbedder) -> psycopg.Connection:
    db.init_schema(conn, DIMS)
    ingest_path(conn, EXAMPLES, embedder, chunk_size=600, overlap=100, extra_metadata={"set": "ex"})
    return conn


def test_init_is_idempotent_and_records_dims(conn: psycopg.Connection) -> None:
    first = db.init_schema(conn, DIMS)
    second = db.init_schema(conn, DIMS)
    assert first.applied == second.applied
    assert db.stored_dims(conn) == DIMS
    assert first.pgvector_version
    for idx in ("chunks_embedding_hnsw_idx", "chunks_content_tsv_idx", "chunks_metadata_idx"):
        assert db.index_exists(conn, idx)


def test_init_refuses_dimension_change(conn: psycopg.Connection) -> None:
    db.init_schema(conn, DIMS)
    with pytest.raises(db.SchemaError, match=str(DIMS)):
        db.init_schema(conn, DIMS * 2)


def test_diskann_migration_is_safe_without_extension(conn: psycopg.Connection) -> None:
    report = db.init_schema(conn, DIMS, diskann=True)
    if db.extension_available(conn, "pg_diskann"):
        assert report.diskann_index
    else:
        assert not report.diskann_index
        assert any("pg_diskann" in n for n in report.notices)


def test_ingest_counts_and_skips_unchanged(
    conn: psycopg.Connection, embedder: HashEmbedder
) -> None:
    db.init_schema(conn, DIMS)
    r1 = ingest_path(conn, EXAMPLES, embedder, chunk_size=600, overlap=100)
    assert r1.files_ingested == r1.files_seen >= 5
    assert db.counts(conn)["chunks"] == r1.chunks_written
    r2 = ingest_path(conn, EXAMPLES, embedder, chunk_size=600, overlap=100)
    assert r2.files_unchanged == r1.files_seen
    assert r2.chunks_written == 0
    r3 = ingest_path(conn, EXAMPLES, embedder, chunk_size=600, overlap=100, force=True)
    assert r3.files_ingested == r1.files_seen
    assert db.counts(conn)["chunks"] == r1.chunks_written  # replaced, not duplicated


def test_reingest_changed_file_and_prune(
    conn: psycopg.Connection, embedder: HashEmbedder, tmp_path: Path
) -> None:
    db.init_schema(conn, DIMS)
    (tmp_path / "a.md").write_text("# A\nfirst version about pgvector", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\nsomething else", encoding="utf-8")
    ingest_path(conn, tmp_path, embedder)
    (tmp_path / "a.md").write_text("# A\nsecond version about DiskANN", encoding="utf-8")
    (tmp_path / "b.md").unlink()
    report = ingest_path(conn, tmp_path, embedder, prune=True)
    assert report.files_ingested == 1
    assert report.files_deleted == 1
    hits = db.search_fts(conn, "DiskANN", k=5)
    assert [h.source for h in hits] == ["a.md"]
    assert db.search_fts(conn, "first version", k=5) == []


def test_fts_finds_exact_tokens(loaded: psycopg.Connection) -> None:
    hits = db.search_fts(loaded, "maintenance_work_mem", k=3)
    assert hits
    assert all("maintenance_work_mem" in h.content for h in hits)
    assert hits[0].fts_rank == 1


def test_vector_search_returns_k_sorted_by_similarity(
    loaded: psycopg.Connection, embedder: HashEmbedder
) -> None:
    q = embedder.embed(["stop the server to save money on compute"])[0]
    hits = db.search_vector(loaded, q, k=4)
    assert len(hits) == 4
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert [h.vector_rank for h in hits] == [1, 2, 3, 4]


def test_ef_search_parameter_is_accepted(
    loaded: psycopg.Connection, embedder: HashEmbedder
) -> None:
    q = embedder.embed(["hnsw"])[0]
    assert db.search_vector(loaded, q, k=3, ef_search=100)


def test_hybrid_matches_python_rrf_reference(
    loaded: psycopg.Connection, embedder: HashEmbedder
) -> None:
    query = "stop the server when idle"
    qvec = embedder.embed([query])[0]
    candidates = 20
    vec = db.search_vector(loaded, qvec, k=candidates)
    fts = db.search_fts(loaded, query, k=candidates, match="any")
    expected = rrf_fuse(
        {"vector": [h.chunk_id for h in vec], "fts": [h.chunk_id for h in fts]}, k=60, limit=5
    )
    got = db.search_hybrid(loaded, query, qvec, k=5, candidates=candidates)
    assert [h.chunk_id for h in got] == [e.item for e in expected]
    for g, e in zip(got, expected, strict=True):
        assert g.score == pytest.approx(e.score)
        assert g.vector_rank == e.ranks.get("vector")
        assert g.fts_rank == e.ranks.get("fts")


def test_hybrid_ranks_double_hits_first(loaded: psycopg.Connection, embedder: HashEmbedder) -> None:
    query = "Reciprocal Rank Fusion"
    hits = db.search_hybrid(loaded, query, embedder.embed([query])[0], k=3)
    assert hits[0].vector_rank is not None and hits[0].fts_rank is not None
    assert hits[0].source == "hybrid-search.md"


def test_metadata_filters_apply_to_all_modes(
    loaded: psycopg.Connection, embedder: HashEmbedder
) -> None:
    query = "vector index"
    qvec = embedder.embed([query])[0]
    flt = {"ext": "txt"}
    for hits in (
        db.search_vector(loaded, qvec, k=5, filters=flt),
        db.search_fts(loaded, query, k=5, filters=flt),
        db.search_hybrid(loaded, query, qvec, k=5, filters=flt),
    ):
        assert hits
        assert {h.source for h in hits} == {"dba-notes.txt"}
    assert db.search_fts(loaded, query, k=5, filters={"set": "nope"}) == []
    assert db.search_fts(loaded, query, k=5, filters={"set": "ex"})


def test_filter_values_are_parameters_not_sql(loaded: psycopg.Connection) -> None:
    evil = {"ext": "md'); DROP TABLE chunks; --"}
    assert db.search_fts(loaded, "server", k=3, filters=evil) == []
    assert db.counts(loaded)["chunks"] > 0


def test_hnsw_index_used_for_vector_order_by(loaded: psycopg.Connection) -> None:
    with loaded.transaction():
        loaded.execute("SET LOCAL enable_seqscan = off")
        plan = loaded.execute(
            "EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT 5",
            (np.asarray(HashEmbedder(DIMS).embed(["x"])[0], dtype=np.float32),),
        ).fetchall()
    text = "\n".join(r[0] for r in plan)
    assert "chunks_embedding_hnsw_idx" in text


def test_small_benchmark_runs(conn: psycopg.Connection) -> None:
    result = bench.run_benchmark(
        conn, n=2000, dims=32, queries=20, k=10, ef_search=(10, 80), diskann=False
    )
    assert result.exact_recall == pytest.approx(1.0)
    assert result.builds[0].index == "hnsw" and result.builds[0].size_bytes > 0
    assert [p.value for p in result.sweeps] == [10, 80]
    assert result.sweeps[-1].recall >= result.sweeps[0].recall
    assert result.sweeps[-1].recall > 0.9
    exists = conn.execute("SELECT to_regclass('pgrag_bench_items')").fetchone()
    assert exists is not None and exists[0] is None  # cleaned up


def test_cli_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PGRAG_DSN", DSN)
    monkeypatch.setenv("PGRAG_EMBED_DIMS", str(DIMS))
    monkeypatch.setenv("PGRAG_EMBED_PROVIDER", "hash")
    with db.connection(DSN, autocommit=True) as c:
        _reset(c)
    try:
        runner = CliRunner()
        r = runner.invoke(cli, ["init"], obj={})
        assert r.exit_code == 0, r.output
        r = runner.invoke(cli, ["ingest", str(EXAMPLES), "--meta", "team=docs", "-q"], obj={})
        assert r.exit_code == 0, r.output
        assert "ingested" in r.output
        for mode in ("vector", "fts", "hybrid"):
            r = runner.invoke(
                cli, ["search", "DiskANN index", "--mode", mode, "-k", "2", "--json"], obj={}
            )
            assert r.exit_code == 0, r.output
            assert '"chunk_id"' in r.output
        r = runner.invoke(cli, ["search", "anything", "--filter", "team=other"], obj={})
        assert r.exit_code == 0
        assert "no results" in r.output
    finally:
        with db.connection(DSN, autocommit=True) as c:
            _reset(c)


def test_selective_filter_still_returns_k_rows(conn: psycopg.Connection) -> None:
    """With pgvector >= 0.8, iterative HNSW scans keep going until k rows pass the filter."""
    db.init_schema(conn, DIMS)
    if not db._supports_iterative_scan(conn):
        pytest.skip("iterative index scans need pgvector >= 0.8")
    rng = np.random.default_rng(0)
    n = 3000
    vecs = rng.standard_normal((n, DIMS)).astype(np.float32)
    with conn.transaction():
        for tag in ("common", "rare"):
            size = n if tag == "common" else 30
            db.upsert_document(
                conn,
                source=f"{tag}.md",
                title=tag,
                content_hash=tag,
                metadata={"tag": tag},
                chunks=[(f"{tag} chunk {i}", 3) for i in range(size)],
                embeddings=vecs[:size],
            )
    conn.execute("ANALYZE chunks")
    with conn.transaction():
        # Force the HNSW path (otherwise the planner may pick the GIN metadata index).
        conn.execute("SET LOCAL enable_seqscan = off")
        conn.execute("SET LOCAL enable_bitmapscan = off")
        hits = db.search_vector(conn, rng.standard_normal(DIMS), k=10, filters={"tag": "rare"})
    assert len(hits) == 10
    assert {h.metadata["tag"] for h in hits} == {"rare"}


def test_hybrid_fts_side_matches_natural_questions(
    loaded: psycopg.Connection, embedder: HashEmbedder
) -> None:
    """A full question rarely has every word in one chunk; hybrid ORs the words."""
    query = "how do I stop paying for the server when I'm not using it?"
    assert db.search_fts(loaded, query, k=5, match="all") == []
    assert db.search_fts(loaded, query, k=5, match="any")
    hits = db.search_hybrid(loaded, query, embedder.embed([query])[0], k=5)
    assert any(h.fts_rank is not None for h in hits)


@pytest.mark.parametrize(
    "query", ["the of and", "", "o'reilly's \"full-text\" & | ! (search)", "'; DROP TABLE x; --"]
)
def test_hybrid_handles_odd_queries(
    loaded: psycopg.Connection, embedder: HashEmbedder, query: str
) -> None:
    hits = db.search_hybrid(loaded, query, embedder.embed([query])[0], k=3)
    assert len(hits) == 3  # vector side always contributes
    assert db.counts(loaded)["chunks"] > 0
