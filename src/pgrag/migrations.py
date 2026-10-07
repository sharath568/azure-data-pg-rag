"""Locate, render and apply the SQL files in ``sql/``.

The SQL lives in plain ``.sql`` files so a DBA can read and run them with
psql without touching Python. The only templated value is ``__DIMS__``
(the vector dimension), which is validated as an integer before it is
substituted. Nothing user-typed is ever spliced into SQL text.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from pgrag.config import MAX_HNSW_DIMS, ConfigError, validate_dims

DIMS_TOKEN = "__DIMS__"
DISKANN_MIGRATION = "003_diskann.sql"
AZURE_AI_SCRIPT = "azure/azure_ai_embeddings.sql"


@dataclass(frozen=True)
class Migration:
    """A rendered SQL file ready to execute."""

    name: str
    sql: str


def sql_dir() -> Path:
    """Directory holding the SQL files.

    Installed wheels carry them inside the package (``pgrag/sql``); a source
    checkout uses the top-level ``sql/`` folder.
    """
    try:
        packaged = resources.files("pgrag") / "sql"
        if packaged.is_dir():
            return Path(str(packaged))
    except (ModuleNotFoundError, TypeError):  # pragma: no cover - defensive
        pass
    repo = Path(__file__).resolve().parents[2] / "sql"
    if repo.is_dir():
        return repo
    raise FileNotFoundError("could not find pgrag SQL files (expected pgrag/sql or ./sql)")


def read_sql(name: str) -> str:
    """Read one SQL file by name, e.g. ``"001_schema.sql"``."""
    path = sql_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"missing SQL file: {name}")
    return path.read_text(encoding="utf-8")


def render_sql(template: str, dims: int) -> str:
    """Substitute the validated vector dimension into a SQL template."""
    validate_dims(dims)
    return template.replace(DIMS_TOKEN, str(int(dims)))


def plan_migrations(dims: int, diskann: bool = False, hnsw: bool = True) -> list[Migration]:
    """Rendered migrations in the order ``pgrag init`` applies them.

    Args:
        dims: embedding dimension for the ``vector(N)`` column.
        diskann: also apply the optional DiskANN migration.
        hnsw: include the HNSW index. pgvector caps HNSW on ``vector`` at
            2000 dimensions, so this must be False for bigger vectors.
    """
    validate_dims(dims)
    if hnsw and dims > MAX_HNSW_DIMS:
        raise ConfigError(
            f"HNSW on vector supports up to {MAX_HNSW_DIMS} dims (got {dims}). "
            "Use a smaller embedding size (text-embedding-3-* accept a dimensions "
            "parameter) or init with --no-hnsw."
        )
    # 002 always runs (it also holds the GIN indexes); HNSW is stripped if off.
    names: list[str] = ["001_schema.sql", "002_indexes.sql"]
    if diskann:
        names.append(DISKANN_MIGRATION)
    names.append("004_hybrid_search.sql")

    migrations = []
    for name in names:
        sql = render_sql(read_sql(name), dims)
        if name == "002_indexes.sql" and not hnsw:
            sql = _strip_hnsw(sql)
        migrations.append(Migration(name, sql))
    return migrations


def _strip_hnsw(sql: str) -> str:
    """Remove the HNSW CREATE INDEX statement from 002_indexes.sql."""
    statements = sql.split(";")
    kept = [s for s in statements if "USING hnsw" not in s]
    return ";".join(kept)
