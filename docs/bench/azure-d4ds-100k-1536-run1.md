## pgrag bench: 100,000 x 1536 dims, 200 queries, recall@10

- Data: synthetic, 64 gaussian clusters, noise 1.0, seed 42, unit-length float32, cosine distance
- Server: PostgreSQL 16.15 on x86_64-pc-linux-gnu, compiled by gcc (GCC) 13.2.0, 64-bit
- pgvector: 0.8.2, pg_diskann available: True
- shared_buffers: 4GB, maintenance_work_mem: 4GB, max_parallel_maintenance_workers: 2
- Client: macOS-27.0.1-arm64-arm-64bit-Mach-O, Python 3.14.8, 18 CPUs
- Load (binary COPY): 81.12 s, table size incl. TOAST 795.5 MiB

### Index builds

| index | build time (s) | size | options |
|---|---:|---:|---|
| hnsw | 184.11 | 781.3 MiB | m=16, ef_construction=64 |
| diskann | 162.67 | 803.0 MiB | - |

### Recall@10 and latency

| index | setting | recall | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| exact (seq scan) | - | 1.000 | 391.72 | 450.56 |
| hnsw | hnsw.ef_search=10 | 0.521 | 37.75 | 115.77 |
| hnsw | hnsw.ef_search=20 | 0.675 | 37.52 | 136.23 |
| hnsw | hnsw.ef_search=40 | 0.812 | 35.45 | 144.52 |
| hnsw | hnsw.ef_search=80 | 0.903 | 36.29 | 165.41 |
| hnsw | hnsw.ef_search=160 | 0.957 | 36.55 | 146.55 |

Notes:

- could not set diskann.l_value_search: invalid configuration parameter name "diskann.l_value_search"
DETAIL:  "diskann" is a reserved prefix.
