# Local benchmark results (sandbox, not Azure)

These are the only benchmark numbers in this repo, and they come from a
throwaway Linux sandbox, **not from Azure Database for PostgreSQL**. Treat
them as "what the code does on a small box", not as a statement about Azure
performance. If you run `pgrag bench` on Azure, please open a PR with your
numbers and the SKU you used.

## Environment

| | |
|---|---|
| Host | Sandbox container, 2 vCPU (Intel Xeon @ 2.80GHz), 7.8 GiB RAM |
| Postgres | PostgreSQL 16.15 (Ubuntu package), default config apart from what pgrag sets per session |
| pgvector | 0.8.0, built from source with `OPTFLAGS=""` (no `-march=native`) |
| pg_diskann | not available (it is Azure-only), so DiskANN was **not** measured |
| shared_buffers | 128MB (Postgres default) |
| maintenance_work_mem | 512MB for run 1, 2GB for run 2 (set per session by `pgrag bench`) |
| Client | Python 3.13 on the same host, connecting over localhost TCP |
| Date | 2026-10-07 |

## Method

`pgrag bench` does this:

1. Generates synthetic, clustered, unit-length float32 vectors (64 gaussian
   clusters, noise 1.0, seed 42) and 200 held-out query vectors from the
   same clusters.
2. Computes the exact top-10 for every query in NumPy (ground truth).
3. Loads the vectors with binary `COPY`, then runs every query as a plain
   sequential scan (`ORDER BY embedding <=> $1 LIMIT 10`) to get the exact
   baseline latency.
4. Builds an HNSW index (`m=16, ef_construction=64`, cosine) and repeats the
   queries at several `hnsw.ef_search` values, measuring recall@10 against
   the ground truth and client-side wall-clock latency per query.

Commands used:

```bash
pgrag bench -n 20000  --dims 384  --queries 200 --out docs/bench/local-20k-384
pgrag bench -n 100000 --dims 1536 --queries 200 --maintenance-work-mem 2GB \
            --out docs/bench/local-100k-1536
```

Raw JSON is next to each Markdown file in [`docs/bench/`](bench/).

### Run 1: 20,000 x 384 dims, 200 queries, recall@10

- Data: synthetic, 64 gaussian clusters, noise 1.0, seed 42, unit-length float32, cosine distance
- Server: PostgreSQL 16.15 (Ubuntu 16.15-0ubuntu0.24.04.1) on x86_64-pc-linux-gnu, compiled by gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, 64-bit
- pgvector: 0.8.0, pg_diskann available: False
- shared_buffers: 128MB, maintenance_work_mem: 512MB, max_parallel_maintenance_workers: 2
- Client: Linux-6.18.44-fc-v77-x86_64-with-glibc2.39, Python 3.13.16, 2 CPUs
- Load (binary COPY): 0.21 s, table size incl. TOAST 31.5 MiB

#### Index builds

| index | build time (s) | size | options |
|---|---:|---:|---|
| hnsw | 3.37 | 39.1 MiB | m=16, ef_construction=64 |

#### Recall@10 and latency

| index | setting | recall | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| exact (seq scan) | - | 1.000 | 11.61 | 12.91 |
| hnsw | hnsw.ef_search=10 | 0.860 | 0.49 | 0.70 |
| hnsw | hnsw.ef_search=20 | 0.958 | 0.53 | 0.75 |
| hnsw | hnsw.ef_search=40 | 0.990 | 0.67 | 0.93 |
| hnsw | hnsw.ef_search=80 | 0.999 | 0.75 | 0.96 |
| hnsw | hnsw.ef_search=160 | 1.000 | 0.95 | 1.26 |

Notes:

- pg_diskann not available on this server; DiskANN skipped.

### Run 2: 100,000 x 1536 dims, 200 queries, recall@10

- Data: synthetic, 64 gaussian clusters, noise 1.0, seed 42, unit-length float32, cosine distance
- Server: PostgreSQL 16.15 (Ubuntu 16.15-0ubuntu0.24.04.1) on x86_64-pc-linux-gnu, compiled by gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, 64-bit
- pgvector: 0.8.0, pg_diskann available: False
- shared_buffers: 128MB, maintenance_work_mem: 2GB, max_parallel_maintenance_workers: 2
- Client: Linux-6.18.44-fc-v77-x86_64-with-glibc2.39, Python 3.13.16, 2 CPUs
- Load (binary COPY): 4.98 s, table size incl. TOAST 795.5 MiB

#### Index builds

| index | build time (s) | size | options |
|---|---:|---:|---|
| hnsw | 128.52 | 781.3 MiB | m=16, ef_construction=64 |

#### Recall@10 and latency

| index | setting | recall | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| exact (seq scan) | - | 1.000 | 628.53 | 713.23 |
| hnsw | hnsw.ef_search=10 | 0.520 | 1.68 | 2.66 |
| hnsw | hnsw.ef_search=20 | 0.673 | 2.28 | 3.13 |
| hnsw | hnsw.ef_search=40 | 0.823 | 3.23 | 4.59 |
| hnsw | hnsw.ef_search=80 | 0.920 | 4.46 | 6.00 |
| hnsw | hnsw.ef_search=160 | 0.964 | 5.94 | 7.93 |

Notes:

- pg_diskann not available on this server; DiskANN skipped.

## What I take from this

- **The index matters more than anything else.** At 100k x 1536 an exact scan
  took about 630 ms per query (p50). HNSW answered in 2 to 6 ms depending on
  `ef_search`. At 20k x 384 the exact scan was about 12 ms and HNSW under 1 ms.
- **`ef_search` is the recall dial.** Recall climbs steadily as `ef_search`
  goes up and latency grows slowly. The default of 40 was fine for the small
  set and too low for the large synthetic one. Measure on your own data.
- **These synthetic vectors are harder than real embeddings at 1536 dims.**
  With noise 1.0 in 1536 dimensions, neighbours inside a cluster are almost
  equidistant, which pushes recall down. Real text embeddings usually have
  more structure. Do not read 0.82 recall at `ef_search=40` as a property of
  pgvector; read it as "tune `ef_search` with your own queries".
- **Index size is predictable.** pgvector stores each HNSW element on 8 KB
  pages without splitting it, so a 1536-dim element takes a whole page:
  100,000 rows gave 781.3 MiB, exactly 8 KiB per row. 384-dim elements share
  pages (39.1 MiB for 20,000 rows, about 2 KiB per row). `pgrag cost` uses
  this page-aware model and a unit test pins it to these two measurements.
- **Build time and memory.** The 100k x 1536 build took about 2 minutes on 2
  vCPUs with `maintenance_work_mem=2GB`. On a Burstable B1ms (1 vCore, 2 GiB
  RAM in total) you cannot give the build that much memory, and the index
  plus the table (about 0.8 GiB each here) will not stay cached. That is why
  the infra README suggests a temporary General Purpose server for benchmarks.
- **Run-to-run noise.** HNSW builds are randomised, so recall at low
  `ef_search` moves by a point or two between runs (across three runs at
  20k x 384, `ef_search=10` gave 0.832, 0.841 and 0.860).

## Filtered vector search (pgvector 0.8 iterative scans)

One more real observation, from the integration test
`test_selective_filter_still_returns_k_rows`: 3,030 chunks, of which only 30
carry the tag `rare`, and a vector search for the 10 nearest `rare` chunks
with the HNSW index forced.

| `hnsw.iterative_scan` | rows returned (asked for 10) |
|---|---:|
| off (pgvector default) | 0 |
| `relaxed_order` | 10 |

Without iterative scans, HNSW hands back its `ef_search` best candidates and
the `WHERE` filter throws all of them away. pgrag turns on
`hnsw.iterative_scan = relaxed_order` for filtered searches when pgvector is
0.8 or newer.

## Not measured

- Anything on Azure. No Azure resources were used for these numbers.
- DiskANN (`pg_diskann`). The bench runs it automatically when the extension
  exists, so the first Azure run will fill this gap.
- Concurrency / throughput. Every query here ran one at a time.
