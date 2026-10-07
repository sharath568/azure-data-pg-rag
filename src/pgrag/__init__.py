"""pgrag: retrieval-augmented generation inside PostgreSQL.

One database holds the documents, the chunks, the embeddings, the full-text
index and the vector index. Built for Azure Database for PostgreSQL Flexible
Server, runs anywhere pgvector runs.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
