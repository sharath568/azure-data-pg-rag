"""Pure-Python parts of the benchmark (no database)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pgrag.bench import (
    BenchResult,
    IndexBuild,
    LatencyStats,
    SweepPoint,
    exact_topk,
    latency_stats,
    normalize_rows,
    recall_at_k,
    synthetic_dataset,
    to_markdown,
)


def test_synthetic_dataset_shape_norm_and_determinism() -> None:
    a, qa = synthetic_dataset(500, 20, 32, seed=7)
    b, qb = synthetic_dataset(500, 20, 32, seed=7)
    assert a.shape == (500, 32) and qa.shape == (20, 32)
    assert a.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(qa, qb)
    c, _ = synthetic_dataset(500, 20, 32, seed=8)
    assert not np.array_equal(a, c)


def test_synthetic_dataset_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        synthetic_dataset(0, 1, 8)
    with pytest.raises(ValueError):
        synthetic_dataset(10, 1, 0)


def test_normalize_rows_handles_zero_rows() -> None:
    x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = normalize_rows(x)
    np.testing.assert_allclose(out[0], [0.6, 0.8])
    np.testing.assert_array_equal(out[1], [0.0, 0.0])


def test_exact_topk_matches_brute_force_and_is_one_based() -> None:
    data, queries = synthetic_dataset(300, 7, 16, seed=1)
    got = exact_topk(data, queries, k=5, block=3)
    sims = queries @ data.T
    expected = np.argsort(-sims, axis=1, kind="stable")[:, :5] + 1
    np.testing.assert_array_equal(got, expected)
    assert got.min() >= 1


def test_exact_topk_k_larger_than_data() -> None:
    data, queries = synthetic_dataset(4, 2, 8)
    assert exact_topk(data, queries, k=10).shape == (2, 4)


def test_recall_at_k() -> None:
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    assert recall_at_k([[1, 2, 3], [4, 5, 6]], truth, 3) == 1.0
    assert recall_at_k([[1, 2, 9], [9, 9, 9]], truth, 3) == pytest.approx((2 / 3 + 0) / 2)
    assert recall_at_k([[3, 2, 1], [6, 5, 4]], truth, 3) == 1.0  # order does not matter
    assert recall_at_k([], np.empty((0, 3)), 3) == 0.0
    with pytest.raises(ValueError):
        recall_at_k([[1]], truth, 3)


def test_latency_stats_in_ms() -> None:
    stats = latency_stats([0.001] * 95 + [0.010] * 5)
    assert stats.p50_ms == pytest.approx(1.0)
    assert stats.p95_ms == pytest.approx(1.0, abs=0.5)
    assert stats.mean_ms == pytest.approx(1.45)
    assert latency_stats([]) == LatencyStats(0.0, 0.0, 0.0)


def _result() -> BenchResult:
    r = BenchResult(
        n=1000,
        dims=8,
        queries=10,
        k=10,
        seed=1,
        clusters=4,
        noise=1.0,
        environment={
            "server_version": "PostgreSQL 16",
            "pgvector": "0.8.0",
            "pg_diskann_available": False,
        },
        load_seconds=0.1,
        table_size_bytes=2 * 1024 * 1024,
        exact_latency=LatencyStats(5.0, 6.0, 5.5),
        exact_recall=1.0,
    )
    r.builds.append(IndexBuild("hnsw", 1.5, 3 * 1024 * 1024, {"m": 16}))
    r.sweeps.append(SweepPoint("hnsw", "hnsw.ef_search", 40, 0.98, LatencyStats(0.5, 0.9, 0.6)))
    r.notes.append("pg_diskann not available")
    return r


def test_markdown_report_contains_tables_and_environment() -> None:
    md = to_markdown(_result())
    assert "1,000 x 8 dims" in md
    assert "| hnsw | 1.50 | 3.0 MiB | m=16 |" in md
    assert "| hnsw | hnsw.ef_search=40 | 0.980 | 0.50 | 0.90 |" in md
    assert "| exact (seq scan) | - | 1.000 | 5.00 | 6.00 |" in md
    assert "pgvector: 0.8.0" in md
    assert "- pg_diskann not available" in md


def test_json_report_round_trips() -> None:
    data = json.loads(_result().to_json())
    assert data["sweeps"][0]["latency"]["p50_ms"] == 0.5
    assert data["builds"][0]["size_bytes"] == 3 * 1024 * 1024
