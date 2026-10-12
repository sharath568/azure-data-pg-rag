# pgrag: RAG inside Azure Database for PostgreSQL

[![CI](https://github.com/sharath568/azure-data-pg-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/sharath568/azure-data-pg-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Most retrieval-augmented generation (RAG) tutorials start by adding a second
database just for vectors. This repo shows that for a lot of teams you don't
need one. Postgres with
[pgvector](https://github.com/pgvector/pgvector) can store the documents, the
chunks, the embeddings, a full-text index and a vector index side by side,
and answer a hybrid (vector + keyword) query in a single SQL call. On Azure
Database for PostgreSQL Flexible Server you also get DiskANN (`pg_diskann`)
and in-database embeddings (`azure_ai`).

`pgrag` is a small Python CLI and a handful of plain SQL files that do
exactly that. It is built to be cheap: it runs fully offline against a local
Docker container, and the Azure setup is a Burstable B1ms server plus
pay-per-token Azure OpenAI, with a budget alert.

It goes with the article **"RAG Without a Second Database"**
([draft](docs/article-draft.md)).

## Why one database

I spent years as an Oracle DBA before moving into architecture work, and
the thing that bothers me about the "add a vector store" default is
everything that comes with it: a second copy of your data, a sync pipeline
that can fall behind, a second set of permissions, backups that are not
consistent with each other, and one more system to patch and pay for.

When the vectors live in the same table as the text:

- a document and its embeddings are written in **one transaction**
- **backups, point-in-time restore and replicas** cover the vectors too
- **metadata filters, row-level security and joins** work on search results
- **keyword search and vector search** run against the same rows, so hybrid
  search is one query, not two services and some glue code
- there is **one bill and one thing to monitor**

There are cases where a dedicated vector database earns its place (see
[Limitations](#limitations)). For a team with up to a few million chunks
that already runs Postgres, start here.

## Architecture

```mermaid
flowchart LR
    files["Markdown / text files"] -->|"pgrag ingest<br/>chunk + embed"| chunks

    subgraph pg["Azure Database for PostgreSQL (or local pgvector)"]
        direction TB
        docs[("documents")]
        chunks[("chunks<br/>content, metadata jsonb,<br/>embedding vector(1536),<br/>content_tsv tsvector")]
        idx["HNSW or DiskANN index<br/>GIN full-text index<br/>GIN metadata index"]
        fn["pgrag_hybrid_search()<br/>vector + full-text, fused with RRF"]
        docs --- chunks --- idx
        chunks --> fn
    end

    q["question"] -->|"embed query<br/>(Azure OpenAI or local hash)"| fn
    fn -->|"top-k chunks"| llm["Azure OpenAI<br/>gpt-4.1-mini"]
    llm --> a["answer with [1] [2] citations"]
```

Embeddings come from Azure OpenAI `text-embedding-3-small`, or, for free
offline runs, a deterministic hashing embedder. On Azure you can also let the
database call Azure OpenAI itself through the `azure_ai` extension
([`sql/azure/azure_ai_embeddings.sql`](sql/azure/azure_ai_embeddings.sql)).

## 5-minute local quickstart (free)

You need Docker and Python 3.10+.

```bash
git clone https://github.com/sharath568/azure-data-pg-rag.git
cd azure-data-pg-rag
docker compose up -d                 # Postgres 16 + pgvector on localhost:5432
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pgrag init                           # extensions, tables, indexes, hybrid function
pgrag ingest examples/docs           # chunk + embed the sample docs (hash embedder, no API)
pgrag search "how do I stop paying for the server when I'm not using it?"
```

This is real output from the sample docs with the offline hash embedder:

```text
1. [0.0328] flexible-server-costs.md  (vector #1, fts #1)
   # Keeping Azure Database for PostgreSQL costs low Azure Database for PostgreSQL Flexible Server bills compute by the hour and storage by the GiB-month. The B...
2. [0.0323] hybrid-search.md  (vector #2, fts #2)
   # Why hybrid search Vector search is good at meaning. Ask "how do I pause the database to save money" and it can find a passage about stopping the server eve...
3. [0.0310] flexible-server-costs.md  (vector #4, fts #5)
   hours per month of a Burstable B1ms server and 32 GB of storage for the first 12 months. One server running all month fits inside that allowance. Set a budge...
```

The number in brackets is the RRF score; the ranks show where each chunk
landed in the vector list and the full-text list.

A few more things to try:

```bash
pgrag search "maintenance_work_mem" --mode fts         # exact token match
pgrag search "pause the database" --mode vector -k 3
pgrag ingest examples/docs --meta team=platform --force
pgrag search "index" --filter team=platform --filter ext=txt
pgrag search "DiskANN" --json
pgrag cost --docs 50000 --hours 200
pgrag bench -n 20000 --dims 384                        # takes a few seconds
pgrag ask "what is RRF?"   # needs Azure OpenAI; without it pgrag says so and exits
```

The hash embedder only knows which words overlap, not what they mean. It is
there so you can try everything without an API key. For real retrieval
quality, switch to Azure OpenAI.

## Azure quickstart

The Azure setup is deliberately small: Flexible Server **Burstable
Standard_B1ms**, 32 GiB storage, no HA, PostgreSQL 16, the `azure.extensions`
allow-list set to `VECTOR,PG_DISKANN,AZURE_AI`, a firewall rule for your IP,
an Azure OpenAI account with `text-embedding-3-small` and `gpt-4.1-mini`
(pay per token), and a resource-group budget that e-mails you at 50, 80 and
100 % of 10 USD. Details and caveats are in [infra/README.md](infra/README.md).

```bash
az login
BUDGET_EMAIL=you@example.com ./scripts/up.sh   # deploys infra/main.bicep, writes .env.azure
cp .env.azure .env

pgrag init --diskann        # DiskANN index if pg_diskann is available, skipped otherwise
pgrag ingest examples/docs  # now embedded with text-embedding-3-small
pgrag ask "How do I keep the Azure bill low for this setup?"

./scripts/stop.sh           # stop compute when idle (storage is still billed)
./scripts/down.sh           # delete the resource group when you are done
```

`.env.azure` sets `PGRAG_EMBED_PROVIDER=azure`. Embedding sizes must match
the column, so stick with one embedding model per database (`pgrag init`
refuses to change the dimension of an existing schema).

### In-database embeddings (Azure only)

With the `azure_ai` extension, Postgres can call Azure OpenAI directly. The
script [`sql/azure/azure_ai_embeddings.sql`](sql/azure/azure_ai_embeddings.sql)
stores the endpoint and key, backfills `embedding` for any chunk that lacks
one, and creates `pgrag_hybrid_search_text(query_text, ...)`, which embeds the
question inside the database and runs the hybrid search in one round trip:

```bash
psql "$PGRAG_DSN" -v endpoint="$AZURE_OPENAI_ENDPOINT" -v api_key="$AZURE_OPENAI_API_KEY" \
     -v deployment=text-embedding-3-small -f sql/azure/azure_ai_embeddings.sql
psql "$PGRAG_DSN" -c "SELECT chunk_id, round(score::numeric, 4), left(content, 60)
                      FROM pgrag_hybrid_search_text('stop the server when idle', 3);"
```

It does not run anywhere else, and pgrag never applies it automatically.

## How hybrid search works

Vector search is good at meaning ("pause the database" finds "stop the
server"). Full-text search is good at exact tokens: error codes, parameter
names like `maintenance_work_mem`, SKU names like `Standard_B1ms`. Hybrid
search runs both and merges them with **Reciprocal Rank Fusion**:

```text
score(chunk) = sum over lists of  1 / (60 + rank in that list)
```

A chunk ranked 1st by vectors and 3rd by full-text scores
`1/61 + 1/63 = 0.0323`. A chunk only the vector side found, at rank 1, scores
`1/61 = 0.0164`. RRF only looks at ranks, so you never have to put a cosine
similarity and a `ts_rank` on the same scale.

All of it is one SQL function,
[`pgrag_hybrid_search`](sql/004_hybrid_search.sql):

1. **Vector candidates:** `ORDER BY embedding <=> $query LIMIT 50` in its own
   CTE so the planner uses the HNSW / DiskANN index.
2. **Full-text candidates:** the question becomes an OR of its words
   (`plainto_tsquery`, with `&` swapped for `|`), ranked with `ts_rank_cd`.
   I started with `websearch_to_tsquery`, which requires every word. A real
   question almost never has all its words in one chunk, so the keyword side
   came back empty and hybrid quietly turned into plain vector search. The
   `pgrag search --mode fts` command still defaults to all-words matching
   (and supports `"quoted phrases"` and `-exclusions`); use `--match any` to
   get the hybrid behaviour.
3. **Fuse:** a `FULL OUTER JOIN` of the two ranked lists, summing
   `1 / (rrf_k + rank)`.
4. **Filter:** both sides apply `metadata @> $filter`, so a `--filter
   team=platform` restricts the vector and keyword candidates alike.

A plain Python version lives in [`src/pgrag/rrf.py`](src/pgrag/rrf.py), and
an integration test checks that the SQL function returns exactly the same
ids, ranks and scores.

**Filtered vector search needs pgvector 0.8.** An HNSW scan returns its best
`ef_search` candidates and the `WHERE` clause filters afterwards. With a
selective filter that can leave nothing. In an integration test with 3,030
chunks, 30 of them tagged `rare`, a nearest-10 search filtered to `rare` (HNSW
forced) returned **0 rows** without iterative scans and **10 rows** with
`hnsw.iterative_scan = relaxed_order`. pgrag turns that setting on for
filtered searches when pgvector is 0.8 or newer.

## Benchmark

`pgrag bench` generates synthetic clustered vectors, computes the exact top-10
in NumPy, loads the vectors with binary `COPY`, and measures recall@10 and
p50/p95 latency for an exact scan and for HNSW at several `ef_search` values.
It also runs DiskANN when `pg_diskann` exists. It writes Markdown and JSON.

### On Azure (2026-10-11)

Azure Database for PostgreSQL Flexible Server, General Purpose
`Standard_D4ds_v5` (4 vCores, 16 GiB), PostgreSQL 16.15, pgvector 0.8.2,
pg_diskann 0.6.5, Central US. Queried from a laptop over the internet, one
query at a time, so every latency includes a ~20 ms round trip. 100,000 x
1536 synthetic vectors, 200 queries
([report](docs/bench/azure-d4ds-100k-1536.md)):

| index | setting | recall@10 | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| exact scan | - | 1.000 | 387.22 | 602.05 |
| HNSW | ef_search=40 | 0.787 | 23.20 | 25.24 |
| HNSW | ef_search=80 | 0.892 | 23.55 | 26.25 |
| HNSW | ef_search=160 | 0.950 | 23.80 | 26.94 |
| DiskANN | l_value_is=40 | 0.858 | 23.36 | 27.09 |
| DiskANN | l_value_is=80 | 0.952 | 23.57 | 26.06 |
| DiskANN | l_value_is=160 | **0.987** | 24.02 | 26.88 |

| index | build | size |
|---|---:|---:|
| HNSW (m=16, ef_construction=64, `maintenance_work_mem=4GB`) | 162.8 s | 781.3 MiB |
| DiskANN (defaults) | 139.2 s | 803.0 MiB |

What I take from it:

- **DiskANN gave more recall per setting than HNSW** on this data: 0.952 at
  `l_value_is=80` against HNSW's 0.950 at `ef_search=160`, and 0.987 at
  `l_value_is=160`, beyond anything HNSW reached in this sweep (it would
  need a higher `ef_search` than 160). It also built faster. Index size was
  about the same.
- **Over the internet, the index search is not the bottleneck.** Every ANN
  setting landed at 23 to 24 ms p50, which is the network round trip. Server
  side, the differences are a few milliseconds at most (the local run below
  had HNSW at 3 to 6 ms). Pick the setting by recall.
- **The exact scan is 16x slower** (387 ms) than any index here. At 100k x
  1536 you want an index.
- **HNSW builds are not deterministic.** A first run on the same server got
  0.521 to 0.957 recall where this run got 0.477 to 0.950
  ([run 1](docs/bench/azure-d4ds-100k-1536-run1.md); its DiskANN step failed
  on the bug below). HNSW picks each vector's layer at random, so two builds
  of the same data give different graphs. Run a sweep more than once.

The first run also caught a bug: Azure's DiskANN search setting is
`diskann.l_value_is`, not `diskann.l_value_search`. Setting the wrong name
fails with `"diskann" is a reserved prefix`, and run 1 recorded the failure
as a note instead of DiskANN results. Fixed in `bench.py`.

### Local sandbox

The first numbers came from a **local sandbox container (2 vCPU, 7.8 GiB
RAM, PostgreSQL 16.15, pgvector 0.8.0)**, where DiskANN was not available.
Full details and caveats: [docs/bench-local.md](docs/bench-local.md).

| data | index | setting | recall@10 | p50 ms | p95 ms |
|---|---|---|---:|---:|---:|
| 20k x 384 | exact scan | - | 1.000 | 11.61 | 12.91 |
| 20k x 384 | HNSW | ef_search=40 | 0.990 | 0.67 | 0.93 |
| 20k x 384 | HNSW | ef_search=80 | 0.999 | 0.75 | 0.96 |
| 100k x 1536 | exact scan | - | 1.000 | 628.53 | 713.23 |
| 100k x 1536 | HNSW | ef_search=40 | 0.823 | 3.23 | 4.59 |
| 100k x 1536 | HNSW | ef_search=160 | 0.964 | 5.94 | 7.93 |

Index builds (m=16, ef_construction=64): 20k x 384 took 3.4 s and 39.1 MiB;
100k x 1536 took 128.5 s and 781.3 MiB with `maintenance_work_mem=2GB`.

The synthetic 1536-dim data is harder than real embeddings, so read the 100k
recall numbers as "tune on your own data", not as a pgvector or DiskANN
limit. All runs are single-client, sequential queries, so they say nothing
about throughput.

## Cost

`pgrag cost` estimates monthly cost for a corpus from a few constants
(text-embedding-3-small at $0.02 per 1M tokens, gpt-4.1-mini token prices, and
reference hourly prices for a few Flexible Server SKUs). **The constants are
reference values, not live prices. Check the
[Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/)
before you rely on any number.**

```text
$ pgrag cost
SKU Standard_B1ms, 730 h/month, 32 GiB storage, 1,000 asks/month

| docs | chunks | one-time embed $ | compute $/mo | storage $/mo | queries $/mo | total $/mo | data GiB | HNSW GiB | HNSW fits RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1,000 | 7,000 | 0.0350 | 12.41 | 3.68 | 1.48 | 17.57 | 0.107 | 0.053 | yes |
| 10,000 | 70,000 | 0.3500 | 12.41 | 3.68 | 1.48 | 17.59 | 1.070 | 0.534 | yes |
| 100,000 | 700,000 | 3.5000 | 12.41 | 3.68 | 1.48 | 17.75 | 10.697 | 5.341 | NO |
```

What I take from it:

- **Embedding is the cheap part.** 10,000 documents of ~1,500 tokens cost
  about 35 cents to embed once with text-embedding-3-small.
- **Compute hours are the real cost.** Stop the server when idle
  (`./scripts/stop.sh`); `--hours 200` shows the difference. With
  `--free-tier`, B1ms compute and 32 GiB storage come out at zero for the
  first 12 months of an Azure free account.
- **Memory is the real limit.** The HNSW size column uses a page-aware model
  that matches the measured index sizes above within 5 %. At 100k documents
  the index will not fit in a B1ms; size up or look at DiskANN.

My own budget for this whole series is under 100 USD of Azure spend. The plan
is B1ms most of the time, stopped when idle, a General Purpose server only for
a couple of benchmark hours, and `down.sh` at the end.

## Commands

| command | what it does |
|---|---|
| `pgrag init [--diskann] [--no-hnsw]` | Create extensions, tables, indexes and the hybrid function. Idempotent. |
| `pgrag ingest PATH [--meta k=v] [--force] [--prune]` | Chunk (with overlap), embed and store `.md` / `.txt` files. Unchanged files are skipped by content hash. |
| `pgrag search "q" [--mode vector\|fts\|hybrid] [-k 5] [--filter k=v] [--match all\|any] [--json]` | Search. Default mode is hybrid; `--match` applies to fts mode. |
| `pgrag ask "q" [-k 5]` | Retrieve with hybrid search, answer with Azure OpenAI chat, cite sources. Exits with code 2 and a clear message if Azure OpenAI is not configured. |
| `pgrag bench [-n N] [--dims D] [--out path]` | Synthetic recall / latency benchmark, Markdown + JSON. |
| `pgrag cost [--docs N ...] [--sku ...] [--hours H] [--free-tier]` | Monthly cost estimate. |
| `pgrag config` | Show effective settings, secrets masked. |

Settings come from environment variables or a `.env` file; see
[.env.example](.env.example).

## Project layout

```text
sql/                    schema, indexes, optional DiskANN, hybrid search function
sql/azure/              azure_ai in-database embeddings (Azure only)
src/pgrag/              chunking, embeddings, db access, RRF reference, bench, cost, CLI
tests/unit/             no database needed
tests/integration/      need PGRAG_TEST_DSN (Postgres + pgvector)
infra/                  main.bicep + notes for the low-cost Azure setup
scripts/                up.sh, down.sh, stop.sh, start.sh
examples/docs/          small sample corpus
docs/                   benchmark results and the article draft
```

## Running the tests

```bash
pytest -m "not integration"            # unit tests, no database
docker compose up -d                   # creates pgrag and pgrag_test databases
PGRAG_TEST_DSN=postgresql://postgres:postgres@localhost:5432/pgrag_test pytest
ruff check . && ruff format --check .
```

The integration tests drop and recreate pgrag's tables in the
`PGRAG_TEST_DSN` database, so point it at a scratch database.

## Limitations

Being upfront about what this is and isn't:

- **It is a reference implementation, not a framework.** Markdown and text
  only, a simple character-based chunker, single-turn `ask`, no streaming.
- **The hash embedder is not semantic.** It exists for free demos and tests.
- **Full-text search is English only** (`to_tsvector('english', ...)`).
- **HNSW on `vector` tops out at 2,000 dimensions.** `text-embedding-3-large`
  (3,072) would need `halfvec` or a shorter `dimensions` setting; pgrag does
  not do halfvec yet.
- **DiskANN is tested by the benchmark, not by CI.** The bench ran it on
  Azure (above). CI has no `pg_diskann`, so the migration path is only
  exercised on Azure. The Azure template was deployed on 2026-10-11
  (`Standard_D4ds_v5`, no Azure OpenAI); the first deploy caught a bug,
  fixed in [infra/main.bicep](infra/main.bicep).
- **API key auth only** for Azure OpenAI and password auth for Postgres. Use
  Microsoft Entra ID and private networking for anything real.
- **When a separate vector database makes sense:** hundreds of millions of
  vectors or more, very high vector-only query rates that you want to scale
  apart from your transactional database, or a team that does not run
  Postgres at all. Even then, measure first.

## Contributing

Issues and PRs are welcome, especially Azure benchmark results (please
include the SKU and region). See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) (c) 2026 Sharath Chandra Kampili
