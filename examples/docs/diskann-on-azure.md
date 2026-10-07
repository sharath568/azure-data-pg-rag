# DiskANN on Azure Database for PostgreSQL

DiskANN is a graph-based approximate nearest neighbour algorithm from Microsoft Research designed to keep good recall at large scale without holding the whole index in memory.

On Azure Database for PostgreSQL Flexible Server it is available through the `pg_diskann` extension, which builds on pgvector's `vector` type. Before you can create it, add `PG_DISKANN` (and `VECTOR`) to the `azure.extensions` server parameter. Then run `CREATE EXTENSION pg_diskann CASCADE;`.

Creating the index looks just like HNSW with a different access method:

    CREATE INDEX ON chunks USING diskann (embedding vector_cosine_ops);

At query time the search list size is controlled with the `diskann.l_value_search` setting. As with `hnsw.ef_search`, larger values trade latency for recall.

pg_diskann is specific to Azure. It is not part of community PostgreSQL or the pgvector Docker image, so local development uses HNSW and the same queries keep working when you switch the index on Azure.
