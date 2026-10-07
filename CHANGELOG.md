# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-10-07

First release.

### Added

- SQL migrations: `documents` and `chunks` tables with `vector(N)` embeddings,
  a generated `tsvector` column and `jsonb` metadata; HNSW (cosine), GIN
  full-text and GIN metadata indexes.
- Optional DiskANN index via `pg_diskann`, applied only when the extension
  exists (`pgrag init --diskann`).
- `pgrag_hybrid_search()` SQL function: vector + full-text candidates fused
  with Reciprocal Rank Fusion (k = 60), with jsonb metadata filters.
- Azure-only script for in-database embeddings with the `azure_ai` extension,
  including `pgrag_hybrid_search_text()`.
- Embedding providers: Azure OpenAI (`text-embedding-3-small`) over REST with
  batching and retries, and a free deterministic hash embedder.
- CLI: `init`, `ingest`, `search` (vector / fts / hybrid), `ask` (Azure OpenAI
  chat with citations), `bench` (recall@k, p50/p95, index size and build
  time; Markdown + JSON), `cost`, `config`.
- Filtered vector searches enable `hnsw.iterative_scan` on pgvector >= 0.8.
- Bicep template for a low-cost Azure setup (B1ms, 32 GiB, extension
  allow-list, firewall rule, Azure OpenAI deployments, budget alerts) and
  `up` / `down` / `stop` / `start` scripts.
- Docker Compose for local development, GitHub Actions CI.
- Local sandbox benchmark results in `docs/bench-local.md`.

### Upgrading

`pgrag init` is idempotent and uses `CREATE OR REPLACE FUNCTION`, so re-run
it after upgrading to pick up SQL changes.
