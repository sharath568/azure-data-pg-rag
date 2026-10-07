# Why hybrid search

Vector search is good at meaning. Ask "how do I pause the database to save money" and it can find a passage about stopping the server even though the words differ.

Full-text search is good at exact tokens. Error codes, configuration parameter names, SKU names and product names like `Standard_B1ms` or `maintenance_work_mem` often get blurred by embeddings but match exactly in a `tsvector`.

Hybrid search runs both and fuses the results. Reciprocal Rank Fusion (RRF) is the simplest fusion method that works well: each result gets `1 / (k + rank)` from every list it appears in, with `k = 60`, and the scores are summed. RRF only uses ranks, so you never have to normalise a cosine similarity against a `ts_rank` score.

In PostgreSQL the whole thing is one SQL statement: a CTE for the vector candidates, a CTE for the full-text candidates using `websearch_to_tsquery`, and a full outer join that adds up the RRF scores.

Because everything lives in one database, metadata filters, permissions and transactions apply to both halves of the search at once.
