## pgrag bench: 100,000 x 1536 dims, 200 queries, recall@10

- Data: synthetic, 64 gaussian clusters, noise 1.0, seed 42, unit-length float32, cosine distance
- Server: PostgreSQL 16.15 on x86_64-pc-linux-gnu, compiled by gcc (GCC) 13.2.0, 64-bit
- pgvector: 0.8.2, pg_diskann available: True
- shared_buffers: 4GB, maintenance_work_mem: 4GB, max_parallel_maintenance_workers: 2
- Client: macOS-27.0.1-arm64-arm-64bit-Mach-O, Python 3.14.8, 18 CPUs
- Load (binary COPY): 73.35 s, table size incl. TOAST 795.5 MiB

### Index builds

| index | build time (s) | size | options |
|---|---:|---:|---|
| hnsw | 162.84 | 781.3 MiB | m=16, ef_construction=64 |
| diskann | 139.20 | 803.0 MiB | - |

### Recall@10 and latency

| index | setting | recall | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| exact (seq scan) | - | 1.000 | 387.22 | 602.05 |
| hnsw | hnsw.ef_search=10 | 0.477 | 22.97 | 25.11 |
| hnsw | hnsw.ef_search=20 | 0.625 | 23.08 | 25.45 |
| hnsw | hnsw.ef_search=40 | 0.787 | 23.20 | 25.24 |
| hnsw | hnsw.ef_search=80 | 0.892 | 23.55 | 26.25 |
| hnsw | hnsw.ef_search=160 | 0.950 | 23.80 | 26.94 |
| diskann | diskann.l_value_is=20 | 0.710 | 23.27 | 25.66 |
| diskann | diskann.l_value_is=40 | 0.858 | 23.36 | 27.09 |
| diskann | diskann.l_value_is=80 | 0.952 | 23.57 | 26.06 |
| diskann | diskann.l_value_is=160 | 0.987 | 24.02 | 26.88 |
