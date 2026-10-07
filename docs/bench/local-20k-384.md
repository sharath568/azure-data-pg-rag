## pgrag bench: 20,000 x 384 dims, 200 queries, recall@10

- Data: synthetic, 64 gaussian clusters, noise 1.0, seed 42, unit-length float32, cosine distance
- Server: PostgreSQL 16.15 (Ubuntu 16.15-0ubuntu0.24.04.1) on x86_64-pc-linux-gnu, compiled by gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, 64-bit
- pgvector: 0.8.0, pg_diskann available: False
- shared_buffers: 128MB, maintenance_work_mem: 512MB, max_parallel_maintenance_workers: 2
- Client: Linux-6.18.44-fc-v77-x86_64-with-glibc2.39, Python 3.13.16, 2 CPUs
- Load (binary COPY): 0.21 s, table size incl. TOAST 31.5 MiB

### Index builds

| index | build time (s) | size | options |
|---|---:|---:|---|
| hnsw | 3.37 | 39.1 MiB | m=16, ef_construction=64 |

### Recall@10 and latency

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
