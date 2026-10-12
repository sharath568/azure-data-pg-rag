# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Benchmark results from Azure: Flexible Server `Standard_D4ds_v5`, Central
  US, 100k x 1536, HNSW and DiskANN
  ([docs/bench/azure-d4ds-100k-1536.md](docs/bench/azure-d4ds-100k-1536.md)).

### Fixed

- `infra/main.bicep`: the `azure.extensions` configuration used
  `source: 'user-defined'`, which Azure rejects. Now `user-override`.
- `pgrag bench`: the DiskANN search setting is `diskann.l_value_is`, not
  `diskann.l_value_search`. With the wrong name the DiskANN sweep was
  skipped with a note. Also fixed in the sample docs and the article draft.
- `scripts/up.sh` writes the admin password to `.env.azure` before
  deploying, so a failed deployment no longer loses it, and re-uses it on a
  re-run.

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
