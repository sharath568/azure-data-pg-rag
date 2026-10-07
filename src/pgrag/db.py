"""Database access: connect, initialise the schema, store chunks, search.

All runtime values go through psycopg bind parameters. The SQL here is
static text; the only dynamic bits are the parameters.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from pgrag.config import ConfigError
from pgrag.migrations import plan_migrations

SearchMode = Literal["vector", "fts", "hybrid"]
SEARCH_MODES: tuple[str, ...] = ("vector", "fts", "hybrid")


class SchemaError(RuntimeError):
    """Raised when the database schema does not match what pgrag expects."""


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk."""

    chunk_id: int
    document_id: int
    content: str
    metadata: dict[str, Any]
    score: float
    vector_rank: int | None = None
    fts_rank: int | None = None

    @property
    def source(self) -> str:
        """The document path this chunk came from."""
        return str(self.metadata.get("source", f"document:{self.document_id}"))

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for JSON output."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source": self.source,
            "score": self.score,
            "vector_rank": self.vector_rank,
            "fts_rank": self.fts_rank,
            "metadata": self.metadata,
            "content": self.content,
        }


@dataclass
class InitReport:
    """What ``init_schema`` did."""

    applied: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    diskann_index: bool = False
    pgvector_version: str | None = None


def connect(dsn: str, autocommit: bool = False) -> psycopg.Connection:
    """Open a connection and register the pgvector type adapters.

    The ``vector`` extension must already exist for the adapters to register;
    if it does not (fresh database), adapters are registered after ``init``.
    """
    conn = psycopg.connect(dsn, autocommit=autocommit)
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # vector type not created yet; init_schema registers it later.
        if not autocommit:
            conn.rollback()
    return conn


@contextmanager
def connection(dsn: str, autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Context manager wrapper around :func:`connect`."""
    conn = connect(dsn, autocommit=autocommit)
    try:
        yield conn
    finally:
        conn.close()


def extension_available(conn: psycopg.Connection, name: str) -> bool:
    """True if ``CREATE EXTENSION name`` could work on this server."""
    row = conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = %s", (name,)).fetchone()
    return row is not None


def extension_version(conn: psycopg.Connection, name: str) -> str | None:
    """Installed version of an extension in this database, or None."""
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = %s", (name,)).fetchone()
    return row[0] if row else None


def index_exists(conn: psycopg.Connection, name: str) -> bool:
    """True if an index with this name exists in the current schema search path."""
    row = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (name,)).fetchone()
    return bool(row and row[0])


def stored_dims(conn: psycopg.Connection) -> int | None:
    """Embedding dims recorded by a previous ``init``, if any."""
    exists = conn.execute("SELECT to_regclass('pgrag_meta') IS NOT NULL").fetchone()
    if not exists or not exists[0]:
        return None
    row = conn.execute("SELECT value FROM pgrag_meta WHERE key = 'embed_dims'").fetchone()
    return int(row[0]) if row else None


def init_schema(
    conn: psycopg.Connection,
    dims: int,
    diskann: bool = False,
    hnsw: bool = True,
    embedder_name: str | None = None,
) -> InitReport:
    """Create extensions, tables, indexes and the hybrid search function.

    Idempotent. Refuses to continue if the database was initialised with a
    different embedding size, because mixing sizes would break every query.
    """
    previous = stored_dims(conn)
    if previous is not None and previous != dims:
        raise SchemaError(
            f"database was initialised with {previous}-dim embeddings, not {dims}. "
            "Use the same PGRAG_EMBED_DIMS or start from an empty database."
        )

    report = InitReport()
    notices: list[str] = []

    def on_notice(diag: psycopg.errors.Diagnostic) -> None:
        if diag.message_primary:
            notices.append(diag.message_primary)

    conn.add_notice_handler(on_notice)
    try:
        with conn.transaction():
            for migration in plan_migrations(dims, diskann=diskann, hnsw=hnsw):
                conn.execute(migration.sql)
                report.applied.append(migration.name)
            conn.execute(
                "INSERT INTO pgrag_meta (key, value) VALUES ('embed_dims', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (str(dims),),
            )
            if embedder_name:
                conn.execute(
                    "INSERT INTO pgrag_meta (key, value) VALUES ('embedder', %s) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                    (embedder_name,),
                )
    finally:
        conn.remove_notice_handler(on_notice)

    register_vector(conn)
    report.notices = [n for n in notices if "already exists" not in n]
    report.diskann_index = index_exists(conn, "chunks_embedding_diskann_idx")
    report.pgvector_version = extension_version(conn, "vector")
    return report


def get_document_hash(conn: psycopg.Connection, source: str) -> str | None:
    """Stored content hash for a document source, or None if not ingested."""
    row = conn.execute("SELECT content_hash FROM documents WHERE source = %s", (source,)).fetchone()
    return row[0] if row else None


def upsert_document(
    conn: psycopg.Connection,
    source: str,
    title: str,
    content_hash: str,
    metadata: Mapping[str, Any],
    chunks: Sequence[tuple[str, int]],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Insert or replace a document and all its chunks. Returns the document id.

    ``chunks`` is a list of ``(text, token_count)``. Old chunks for the same
    source are deleted first, inside the caller's transaction.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")
    row = conn.execute(
        """
        INSERT INTO documents (source, title, content_hash, metadata)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (source) DO UPDATE
            SET title = EXCLUDED.title,
                content_hash = EXCLUDED.content_hash,
                metadata = EXCLUDED.metadata,
                ingested_at = now()
        RETURNING id
        """,
        (source, title, content_hash, Jsonb(dict(metadata))),
    ).fetchone()
    assert row is not None
    doc_id = int(row[0])
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))

    chunk_meta = {"source": source, "title": title, **metadata}
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (document_id, chunk_index, content, token_count, metadata, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    doc_id,
                    i,
                    text,
                    tokens,
                    Jsonb(chunk_meta),
                    np.asarray(vec, dtype=np.float32),
                )
                for i, ((text, tokens), vec) in enumerate(zip(chunks, embeddings, strict=True))
            ],
        )
    return doc_id


def delete_missing_documents(conn: psycopg.Connection, keep_sources: Sequence[str]) -> int:
    """Delete documents whose source is not in ``keep_sources``. Returns rows deleted."""
    cur = conn.execute("DELETE FROM documents WHERE NOT (source = ANY(%s))", (list(keep_sources),))
    return cur.rowcount


def counts(conn: psycopg.Connection) -> dict[str, int]:
    """Number of documents and chunks."""
    row = conn.execute(
        "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)"
    ).fetchone()
    assert row is not None
    return {"documents": int(row[0]), "chunks": int(row[1])}


def _filter_json(filters: Mapping[str, Any] | None) -> Jsonb:
    return Jsonb(dict(filters or {}))


def _row_to_result(row: Sequence[Any]) -> SearchResult:
    metadata = row[3]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return SearchResult(
        chunk_id=int(row[0]),
        document_id=int(row[1]),
        content=row[2],
        metadata=dict(metadata or {}),
        score=float(row[4]),
        vector_rank=row[5] if len(row) > 5 else None,
        fts_rank=row[6] if len(row) > 6 else None,
    )


def set_search_params(
    conn: psycopg.Connection,
    ef_search: int | None = None,
    iterative_scan: bool = False,
) -> None:
    """Set pgvector query-time knobs for the current transaction only."""
    if ef_search is not None:
        if ef_search < 1:
            raise ConfigError("ef_search must be >= 1")
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(int(ef_search)),))
    if iterative_scan:
        # pgvector >= 0.8: keep scanning the HNSW graph until enough rows
        # survive the metadata filter, instead of returning too few.
        conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")


def _supports_iterative_scan(conn: psycopg.Connection) -> bool:
    version = extension_version(conn, "vector")
    if not version:
        return False
    try:
        major, minor = (int(x) for x in version.split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= (0, 8)


def search_vector(
    conn: psycopg.Connection,
    query_embedding: Sequence[float],
    k: int = 5,
    filters: Mapping[str, Any] | None = None,
    ef_search: int | None = None,
) -> list[SearchResult]:
    """Nearest chunks by cosine distance. ``score`` is cosine similarity."""
    vec = np.asarray(query_embedding, dtype=np.float32)
    with conn.transaction():
        set_search_params(
            conn, ef_search, iterative_scan=bool(filters) and _supports_iterative_scan(conn)
        )
        rows = conn.execute(
            """
            SELECT c.id, c.document_id, c.content, c.metadata,
                   1 - (c.embedding <=> %(q)s) AS score,
                   row_number() OVER (ORDER BY c.embedding <=> %(q)s, c.id)::int AS vector_rank,
                   NULL::int AS fts_rank
            FROM (
                SELECT * FROM chunks
                WHERE metadata @> %(filter)s AND embedding IS NOT NULL
                ORDER BY embedding <=> %(q)s
                LIMIT %(k)s
            ) AS c
            ORDER BY c.embedding <=> %(q)s, c.id
            """,
            {"q": vec, "filter": _filter_json(filters), "k": k},
        ).fetchall()
    return [_row_to_result(r) for r in rows]


FtsMatch = Literal["all", "any"]

# Two fixed query expressions; the caller picks one by name, never by text.
_TSQUERY_SQL: dict[str, str] = {
    # Web-search syntax: all words must match, "quoted phrases", -exclusions, OR.
    "all": "websearch_to_tsquery('english', %(text)s)",
    # Any word may match; chunks matching more words rank higher. Same
    # expression the hybrid SQL function uses.
    "any": (
        "to_tsquery('simple', replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | '))"
    ),
}


def search_fts(
    conn: psycopg.Connection,
    query_text: str,
    k: int = 5,
    filters: Mapping[str, Any] | None = None,
    match: FtsMatch = "all",
) -> list[SearchResult]:
    """Full-text search ranked with ``ts_rank_cd``.

    Args:
        match: ``"all"`` uses ``websearch_to_tsquery`` (every word must be
            present, supports quotes and ``-word``). ``"any"`` ORs the words,
            which is what hybrid search uses.
    """
    if match not in _TSQUERY_SQL:
        raise ValueError(f"match must be one of {tuple(_TSQUERY_SQL)}")
    sql = f"""
        SELECT c.id, c.document_id, c.content, c.metadata,
               ts_rank_cd(c.content_tsv, q) AS score,
               NULL::int AS vector_rank,
               row_number() OVER (ORDER BY ts_rank_cd(c.content_tsv, q) DESC, c.id)::int
                   AS fts_rank
        FROM chunks c, {_TSQUERY_SQL[match]} AS q
        WHERE c.content_tsv @@ q AND c.metadata @> %(filter)s
        ORDER BY score DESC, c.id
        LIMIT %(k)s
        """
    rows = conn.execute(
        sql,  # type: ignore[arg-type]
        {"text": query_text, "filter": _filter_json(filters), "k": k},
    ).fetchall()
    return [_row_to_result(r) for r in rows]


def search_hybrid(
    conn: psycopg.Connection,
    query_text: str,
    query_embedding: Sequence[float],
    k: int = 5,
    filters: Mapping[str, Any] | None = None,
    rrf_k: int = 60,
    candidates: int = 50,
    ef_search: int | None = None,
) -> list[SearchResult]:
    """Vector + full-text, fused with Reciprocal Rank Fusion in SQL."""
    if candidates < k:
        candidates = k
    vec = np.asarray(query_embedding, dtype=np.float32)
    with conn.transaction():
        set_search_params(
            conn, ef_search, iterative_scan=bool(filters) and _supports_iterative_scan(conn)
        )
        rows = conn.execute(
            """
            SELECT chunk_id, document_id, content, metadata, score, vector_rank, fts_rank
            FROM pgrag_hybrid_search(%s, %s, %s, %s, %s, %s)
            """,
            (query_text, vec, k, _filter_json(filters), rrf_k, candidates),
        ).fetchall()
    return [_row_to_result(r) for r in rows]
