"""SQL file rendering and static checks. No database needed."""

from __future__ import annotations

import re

import pytest

from pgrag.config import ConfigError
from pgrag.migrations import (
    AZURE_AI_SCRIPT,
    DIMS_TOKEN,
    plan_migrations,
    read_sql,
    render_sql,
    sql_dir,
)


def test_sql_dir_contains_all_files() -> None:
    names = {p.name for p in sql_dir().glob("*.sql")}
    assert names == {
        "001_schema.sql",
        "002_indexes.sql",
        "003_diskann.sql",
        "004_hybrid_search.sql",
    }
    assert (sql_dir() / AZURE_AI_SCRIPT).is_file()


@pytest.mark.parametrize("dims", [3, 384, 1536])
def test_render_substitutes_dims(dims: int) -> None:
    sql = render_sql(read_sql("001_schema.sql"), dims)
    assert f"vector({dims})" in sql
    assert DIMS_TOKEN not in sql


@pytest.mark.parametrize("bad", [0, -1, 16001, "1536; DROP TABLE x", 3.5])
def test_render_rejects_bad_dims(bad: object) -> None:
    with pytest.raises(ConfigError):
        render_sql("vector(__DIMS__)", bad)  # type: ignore[arg-type]


def test_default_plan_order_and_content() -> None:
    plan = plan_migrations(1536)
    assert [m.name for m in plan] == ["001_schema.sql", "002_indexes.sql", "004_hybrid_search.sql"]
    all_sql = "\n".join(m.sql for m in plan)
    assert "USING hnsw (embedding vector_cosine_ops)" in all_sql
    assert "USING gin (content_tsv)" in all_sql
    assert "jsonb_path_ops" in all_sql
    assert DIMS_TOKEN not in all_sql


def test_diskann_plan_adds_guarded_migration() -> None:
    plan = plan_migrations(1536, diskann=True)
    assert [m.name for m in plan][2] == "003_diskann.sql"
    sql = plan[2].sql
    assert "pg_available_extensions" in sql
    assert "USING diskann (embedding vector_cosine_ops)" in sql
    assert "EXCEPTION WHEN OTHERS" in sql


def test_no_hnsw_plan_keeps_gin_indexes() -> None:
    sql = next(m.sql for m in plan_migrations(3072, hnsw=False) if m.name == "002_indexes.sql")
    assert "USING hnsw" not in sql
    assert "USING gin (content_tsv)" in sql


def test_hnsw_over_2000_dims_rejected() -> None:
    with pytest.raises(ConfigError, match="2000"):
        plan_migrations(3072)


def test_hybrid_function_uses_rrf_with_k_60() -> None:
    sql = read_sql("004_hybrid_search.sql")
    assert "rrf_k           integer DEFAULT 60" in sql
    assert re.search(r"1\.0 / \(rrf_k \+ vec\.rnk\)", sql)
    assert re.search(r"1\.0 / \(rrf_k \+ fts\.rnk\)", sql)
    assert "FULL OUTER JOIN" in sql
    assert "plainto_tsquery('english', query_text)::text, ' & ', ' | '" in sql
    assert "c.metadata @> filter" in sql


def test_schema_has_generated_tsvector_and_jsonb() -> None:
    sql = read_sql("001_schema.sql")
    assert "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED" in sql
    assert "metadata     jsonb" in sql
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql


def test_core_migrations_do_not_need_azure_extensions() -> None:
    for m in plan_migrations(1536, diskann=True):
        assert "azure_ai" not in m.sql
        assert "azure_openai" not in m.sql


def test_azure_script_is_clearly_marked_and_uses_psql_variables() -> None:
    sql = read_sql(AZURE_AI_SCRIPT)
    assert "AZURE ONLY" in sql
    assert "azure_openai.create_embeddings" in sql
    assert ":'endpoint'" in sql and ":'api_key'" in sql


def test_search_fts_rejects_unknown_match_mode() -> None:
    from pgrag.db import search_fts

    with pytest.raises(ValueError, match="match"):
        search_fts(None, "q", match="some")  # type: ignore[arg-type]
