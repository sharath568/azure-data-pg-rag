# pgvector index basics

pgvector adds a `vector` column type to PostgreSQL along with distance operators. The `<->` operator is Euclidean (L2) distance, `<#>` is negative inner product, and `<=>` is cosine distance. Most text embedding models are compared with cosine distance.

Without an index, a nearest neighbour query is an exact sequential scan. That gives perfect recall but gets slower as the table grows.

## HNSW

HNSW builds a layered graph. It has better speed and recall trade-offs than IVFFlat and does not need a training step, so you can create it on an empty table. The build parameters are `m` (connections per node, default 16) and `ef_construction` (candidate list size while building, default 64).

At query time `hnsw.ef_search` controls how many candidates are explored. The default is 40. Higher values improve recall and cost latency. You can set it per transaction with `SET LOCAL hnsw.ef_search = 100`.

The HNSW index on the `vector` type supports up to 2000 dimensions. For larger embeddings, index a `halfvec` expression instead.

## Building indexes faster

Index builds are much faster when the graph fits in `maintenance_work_mem`. Raise it for the session before `CREATE INDEX`, and allow parallel workers with `max_parallel_maintenance_workers`.

## Filtering

When you combine a vector search with a `WHERE` clause, the index returns candidates first and the filter is applied afterwards. With a selective filter you can get fewer rows than you asked for. pgvector 0.8 added iterative index scans (`hnsw.iterative_scan`) that keep scanning until enough rows pass the filter.
