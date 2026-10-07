"""Ingest a folder of Markdown / text files into Postgres."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from pgrag import db
from pgrag.chunking import chunk_text, iter_documents
from pgrag.embeddings import Embedder


@dataclass
class IngestReport:
    """Counts from one ingest run."""

    files_seen: int = 0
    files_ingested: int = 0
    files_unchanged: int = 0
    files_empty: int = 0
    files_deleted: int = 0
    chunks_written: int = 0
    tokens_embedded: int = 0
    sources: list[str] = field(default_factory=list)


def ingest_path(
    conn: psycopg.Connection,
    root: str | Path,
    embedder: Embedder,
    chunk_size: int = 1000,
    overlap: int = 150,
    extra_metadata: Mapping[str, str] | None = None,
    force: bool = False,
    prune: bool = False,
    progress: Callable[[str], None] | None = None,
) -> IngestReport:
    """Chunk, embed and store every supported file under ``root``.

    Files whose content hash has not changed since the last run are skipped
    (no embedding calls, no cost) unless ``force`` is set. Each file is
    written in its own transaction so a failure halfway through leaves the
    earlier files in place.

    Args:
        conn: an open connection (autocommit is fine; transactions are explicit).
        root: a folder or a single file.
        embedder: any :class:`~pgrag.embeddings.Embedder`.
        chunk_size: maximum characters per chunk.
        overlap: characters shared between consecutive chunks.
        extra_metadata: added to every document and chunk, e.g. ``{"team": "docs"}``.
        force: re-embed even if the file is unchanged.
        prune: delete documents that are no longer present under ``root``.
        progress: optional callback for one-line status messages.
    """
    if prune and Path(root).is_file():
        raise ValueError("prune only makes sense when ingesting a folder")
    report = IngestReport()
    extra = dict(extra_metadata or {})
    say = progress or (lambda _msg: None)

    for doc in iter_documents(root):
        report.files_seen += 1
        report.sources.append(doc.source)
        if not force and db.get_document_hash(conn, doc.source) == doc.content_hash:
            report.files_unchanged += 1
            say(f"unchanged  {doc.source}")
            continue

        chunks = chunk_text(doc.text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            report.files_empty += 1
            say(f"empty      {doc.source}")
            continue

        vectors = embedder.embed([c.text for c in chunks])
        metadata = {**doc.metadata, **extra}
        with conn.transaction():
            db.upsert_document(
                conn,
                source=doc.source,
                title=doc.title,
                content_hash=doc.content_hash,
                metadata=metadata,
                chunks=[(c.text, c.token_estimate) for c in chunks],
                embeddings=vectors,
            )
        report.files_ingested += 1
        report.chunks_written += len(chunks)
        report.tokens_embedded += sum(c.token_estimate for c in chunks)
        say(f"ingested   {doc.source} ({len(chunks)} chunks)")

    if prune:
        with conn.transaction():
            report.files_deleted = db.delete_missing_documents(conn, report.sources)
    return report
