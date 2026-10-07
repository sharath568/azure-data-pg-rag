"""Synthetic vector benchmark: recall@k and latency for HNSW (and DiskANN).

What it does:

1. Generates ``n`` clustered, unit-length float32 vectors plus ``queries``
   held-out query vectors (fixed seed, so runs are repeatable).
2. Computes exact top-k neighbours in NumPy. That is the ground truth.
3. Loads the vectors into a scratch table with binary COPY and times an
   exact (sequential scan) query as the baseline.
4. Builds an HNSW index, records build time and size, then for each
   ``ef_search`` value measures recall@k and per-query latency p50/p95.
5. If ``pg_diskann`` is available, drops HNSW, builds DiskANN and repeats
   with a few ``diskann.l_value_search`` values.

Latency is wall-clock time measured in the client around a prepared query,
so it includes the network round trip. On a local socket that is tiny; on a
remote Azure server it will not be.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from pgrag import db

BENCH_TABLE = "pgrag_bench_items"
DEFAULT_EF_SEARCH = (10, 20, 40, 80, 160)
DEFAULT_L_SEARCH = (20, 40, 80, 160)


@dataclass(frozen=True)
class LatencyStats:
    """Latency summary in milliseconds."""

    p50_ms: float
    p95_ms: float
    mean_ms: float


@dataclass(frozen=True)
class SweepPoint:
    """Recall and latency at one search-time setting."""

    index: str
    param: str
    value: int
    recall: float
    latency: LatencyStats


@dataclass
class IndexBuild:
    """Build stats for one index."""

    index: str
    build_seconds: float
    size_bytes: int
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchResult:
    """Everything one benchmark run measured."""

    n: int
    dims: int
    queries: int
    k: int
    seed: int
    clusters: int
    noise: float
    environment: dict[str, Any]
    load_seconds: float
    table_size_bytes: int
    exact_latency: LatencyStats
    exact_recall: float
    builds: list[IndexBuild] = field(default_factory=list)
    sweeps: list[SweepPoint] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for JSON output."""
        return asdict(self)

    def to_json(self) -> str:
        """Pretty JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=False)


def synthetic_dataset(
    n: int,
    queries: int,
    dims: int,
    seed: int = 42,
    clusters: int = 64,
    noise: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Clustered unit-length float32 data (``n`` x ``dims``) plus held-out queries.

    Data and queries are drawn around the same random cluster centres, so
    queries land near the data without being copies of it. Clustered data is
    closer to real embeddings than uniform noise (uniform random vectors in
    high dimensions are nearly equidistant, which makes ANN recall look worse
    than it is in practice).
    """
    if n < 1 or dims < 1 or queries < 1:
        raise ValueError("n, queries and dims must be positive")
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((clusters, dims)).astype(np.float32)

    def draw(count: int) -> np.ndarray:
        assign = rng.integers(0, clusters, size=count)
        noise_part = noise * rng.standard_normal((count, dims)).astype(np.float32)
        return normalize_rows(centres[assign] + noise_part)

    return draw(n), draw(queries)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    """Scale each row to unit length (zero rows stay zero)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


def exact_topk(data: np.ndarray, queries: np.ndarray, k: int, block: int = 256) -> np.ndarray:
    """Exact top-k ids by cosine similarity (inputs must be unit length).

    Returns an array of shape ``(len(queries), k)`` with 1-based row ids, to
    match the ``id`` column in the bench table.
    """
    k = min(k, len(data))
    out = np.empty((len(queries), k), dtype=np.int64)
    for start in range(0, len(queries), block):
        sims = queries[start : start + block] @ data.T
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part_sims = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-part_sims, axis=1, kind="stable")
        out[start : start + block] = np.take_along_axis(part, order, axis=1) + 1
    return out


def recall_at_k(found: Sequence[Sequence[int]], truth: np.ndarray, k: int) -> float:
    """Mean fraction of the true top-k that each query found."""
    if len(found) != len(truth):
        raise ValueError("found and truth must have the same number of queries")
    if len(found) == 0:
        return 0.0
    total = 0.0
    for got, exp in zip(found, truth, strict=True):
        exp_set = set(int(x) for x in exp[:k])
        total += len(exp_set.intersection(int(x) for x in list(got)[:k])) / max(1, len(exp_set))
    return total / len(found)


def latency_stats(samples_seconds: Sequence[float]) -> LatencyStats:
    """p50 / p95 / mean in milliseconds."""
    if not samples_seconds:
        return LatencyStats(0.0, 0.0, 0.0)
    ms = np.asarray(samples_seconds, dtype=np.float64) * 1000.0
    return LatencyStats(
        p50_ms=round(float(np.percentile(ms, 50)), 3),
        p95_ms=round(float(np.percentile(ms, 95)), 3),
        mean_ms=round(float(ms.mean()), 3),
    )


def environment_info(conn: psycopg.Connection) -> dict[str, Any]:
    """Server and client details worth writing next to any benchmark number."""

    def show(name: str) -> str | None:
        try:
            row = conn.execute("SELECT current_setting(%s, true)", (name,)).fetchone()
        except psycopg.Error:
            return None
        return row[0] if row else None

    version_row = conn.execute("SELECT version()").fetchone()
    return {
        "server_version": version_row[0] if version_row else None,
        "pgvector": db.extension_version(conn, "vector"),
        "pg_diskann_available": db.extension_available(conn, "pg_diskann"),
        "shared_buffers": show("shared_buffers"),
        "maintenance_work_mem": show("maintenance_work_mem"),
        "max_parallel_maintenance_workers": show("max_parallel_maintenance_workers"),
        "client_platform": platform.platform(),
        "client_python": platform.python_version(),
        "client_cpu_count": os.cpu_count(),
    }


def _timed_queries(
    conn: psycopg.Connection, queries: np.ndarray, k: int, warmup: int = 5
) -> tuple[list[list[int]], list[float]]:
    sql = f"SELECT id FROM {BENCH_TABLE} ORDER BY embedding <=> %s LIMIT %s"
    for q in queries[:warmup]:
        conn.execute(sql, (q, k), prepare=True).fetchall()
    found: list[list[int]] = []
    samples: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        rows = conn.execute(sql, (q, k), prepare=True).fetchall()
        samples.append(time.perf_counter() - t0)
        found.append([r[0] for r in rows])
    return found, samples


def _relation_size(conn: psycopg.Connection, name: str) -> int:
    """Size of one index (main fork)."""
    row = conn.execute("SELECT pg_relation_size(to_regclass(%s))", (name,)).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _table_size(conn: psycopg.Connection, name: str) -> int:
    """Table size including TOAST. Vectors over ~2 KB (e.g. 1536 dims) live in TOAST."""
    row = conn.execute("SELECT pg_table_size(to_regclass(%s))", (name,)).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _load(conn: psycopg.Connection, data: np.ndarray) -> float:
    dims = data.shape[1]
    conn.execute(f"DROP TABLE IF EXISTS {BENCH_TABLE}")
    # dims is an int taken from a numpy shape, not user text.
    conn.execute(f"CREATE TABLE {BENCH_TABLE} (id integer PRIMARY KEY, embedding vector({dims}))")
    t0 = time.perf_counter()
    with (
        conn.cursor() as cur,
        cur.copy(f"COPY {BENCH_TABLE} (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy,
    ):
        copy.set_types(["int4", "vector"])
        for i, row in enumerate(data, start=1):
            copy.write_row((i, row))
    conn.execute(f"ANALYZE {BENCH_TABLE}")
    return time.perf_counter() - t0


def run_benchmark(
    conn: psycopg.Connection,
    n: int = 20_000,
    dims: int = 384,
    queries: int = 200,
    k: int = 10,
    ef_search: Sequence[int] = DEFAULT_EF_SEARCH,
    l_search: Sequence[int] = DEFAULT_L_SEARCH,
    m: int = 16,
    ef_construction: int = 64,
    maintenance_work_mem: str | None = "512MB",
    diskann: bool | None = None,
    seed: int = 42,
    clusters: int = 64,
    noise: float = 1.0,
    keep: bool = False,
    progress: Callable[[str], None] | None = None,
) -> BenchResult:
    """Run the full benchmark on an autocommit connection. See module docstring."""
    say = progress or (lambda _msg: None)
    if not conn.autocommit:
        raise ValueError("run_benchmark needs an autocommit connection")
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    if maintenance_work_mem:
        conn.execute(
            "SELECT set_config('maintenance_work_mem', %s, false)", (maintenance_work_mem,)
        )

    say(f"generating {n:,} x {dims} vectors and {queries} queries (seed {seed})")
    data, qvecs = synthetic_dataset(n, queries, dims, seed=seed, clusters=clusters, noise=noise)
    truth = exact_topk(data, qvecs, k)

    say("loading with binary COPY")
    load_seconds = _load(conn, data)
    env = environment_info(conn)
    result = BenchResult(
        n=n,
        dims=dims,
        queries=queries,
        k=k,
        seed=seed,
        clusters=clusters,
        noise=noise,
        environment=env,
        load_seconds=round(load_seconds, 3),
        table_size_bytes=_table_size(conn, BENCH_TABLE),
        exact_latency=LatencyStats(0, 0, 0),
        exact_recall=0.0,
    )

    say("exact baseline (sequential scan)")
    found, samples = _timed_queries(conn, qvecs, k)
    result.exact_latency = latency_stats(samples)
    result.exact_recall = round(recall_at_k(found, truth, k), 4)

    say(f"building HNSW (m={m}, ef_construction={ef_construction})")
    t0 = time.perf_counter()
    conn.execute(
        # m and ef_construction are ints validated by the CLI; DDL cannot take bind params.
        f"CREATE INDEX {BENCH_TABLE}_hnsw ON {BENCH_TABLE} USING hnsw "
        f"(embedding vector_cosine_ops) "
        f"WITH (m = {int(m)}, ef_construction = {int(ef_construction)})"
    )
    result.builds.append(
        IndexBuild(
            "hnsw",
            round(time.perf_counter() - t0, 3),
            _relation_size(conn, f"{BENCH_TABLE}_hnsw"),
            {"m": m, "ef_construction": ef_construction},
        )
    )
    for ef in ef_search:
        conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(int(ef)),))
        found, samples = _timed_queries(conn, qvecs, k)
        point = SweepPoint(
            "hnsw",
            "hnsw.ef_search",
            int(ef),
            round(recall_at_k(found, truth, k), 4),
            latency_stats(samples),
        )
        result.sweeps.append(point)
        say(f"  hnsw ef_search={ef}: recall@{k}={point.recall:.3f} p50={point.latency.p50_ms}ms")
    conn.execute("RESET hnsw.ef_search")

    want_diskann = env["pg_diskann_available"] if diskann is None else diskann
    if want_diskann:
        _bench_diskann(conn, result, qvecs, truth, k, l_search, say)
    else:
        result.notes.append("pg_diskann not available on this server; DiskANN skipped.")

    if not keep:
        conn.execute(f"DROP TABLE IF EXISTS {BENCH_TABLE}")
    return result


def _bench_diskann(
    conn: psycopg.Connection,
    result: BenchResult,
    qvecs: np.ndarray,
    truth: np.ndarray,
    k: int,
    l_search: Sequence[int],
    say: Callable[[str], None],
) -> None:
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_diskann CASCADE")
    except psycopg.Error as exc:
        result.notes.append(f"could not create pg_diskann: {exc}".strip())
        return
    conn.execute(f"DROP INDEX IF EXISTS {BENCH_TABLE}_hnsw")
    say("building DiskANN")
    t0 = time.perf_counter()
    try:
        conn.execute(
            f"CREATE INDEX {BENCH_TABLE}_diskann ON {BENCH_TABLE} "
            "USING diskann (embedding vector_cosine_ops)"
        )
    except psycopg.Error as exc:
        result.notes.append(f"DiskANN index build failed: {exc}".strip())
        return
    result.builds.append(
        IndexBuild(
            "diskann",
            round(time.perf_counter() - t0, 3),
            _relation_size(conn, f"{BENCH_TABLE}_diskann"),
        )
    )
    for value in l_search:
        try:
            conn.execute(
                "SELECT set_config('diskann.l_value_search', %s, false)", (str(int(value)),)
            )
        except psycopg.Error as exc:
            result.notes.append(f"could not set diskann.l_value_search: {exc}".strip())
            break
        found, samples = _timed_queries(conn, qvecs, k)
        point = SweepPoint(
            "diskann",
            "diskann.l_value_search",
            int(value),
            round(recall_at_k(found, truth, k), 4),
            latency_stats(samples),
        )
        result.sweeps.append(point)
        say(f"  diskann l_value_search={value}: recall@{k}={point.recall:.3f}")


def _fmt_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GiB"  # pragma: no cover


def to_markdown(result: BenchResult) -> str:
    """Human-readable Markdown report."""
    env = result.environment
    lines = [
        f"## pgrag bench: {result.n:,} x {result.dims} dims, {result.queries} queries, "
        f"recall@{result.k}",
        "",
        f"- Data: synthetic, {result.clusters} gaussian clusters, noise {result.noise}, "
        f"seed {result.seed}, unit-length float32, cosine distance",
        f"- Server: {env.get('server_version')}",
        f"- pgvector: {env.get('pgvector')}, pg_diskann available: "
        f"{env.get('pg_diskann_available')}",
        f"- shared_buffers: {env.get('shared_buffers')}, maintenance_work_mem: "
        f"{env.get('maintenance_work_mem')}, max_parallel_maintenance_workers: "
        f"{env.get('max_parallel_maintenance_workers')}",
        f"- Client: {env.get('client_platform')}, Python {env.get('client_python')}, "
        f"{env.get('client_cpu_count')} CPUs",
        f"- Load (binary COPY): {result.load_seconds:.2f} s, table size incl. TOAST "
        f"{_fmt_bytes(result.table_size_bytes)}",
        "",
        "### Index builds",
        "",
        "| index | build time (s) | size | options |",
        "|---|---:|---:|---|",
    ]
    for b in result.builds:
        opts = ", ".join(f"{k}={v}" for k, v in b.options.items()) or "-"
        lines.append(f"| {b.index} | {b.build_seconds:.2f} | {_fmt_bytes(b.size_bytes)} | {opts} |")
    lines += [
        "",
        f"### Recall@{result.k} and latency",
        "",
        "| index | setting | recall | p50 ms | p95 ms |",
        "|---|---|---:|---:|---:|",
        f"| exact (seq scan) | - | {result.exact_recall:.3f} | {result.exact_latency.p50_ms:.2f} "
        f"| {result.exact_latency.p95_ms:.2f} |",
    ]
    for p in result.sweeps:
        lines.append(
            f"| {p.index} | {p.param}={p.value} | {p.recall:.3f} | {p.latency.p50_ms:.2f} "
            f"| {p.latency.p95_ms:.2f} |"
        )
    if result.notes:
        lines += ["", "Notes:", ""] + [f"- {n}" for n in result.notes]
    return "\n".join(lines) + "\n"
