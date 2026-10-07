from __future__ import annotations

import pytest

from pgrag import cost
from pgrag.cost import CostInputs, chunks_per_doc, estimate, estimate_many, vector_bytes


def test_embedding_price_constant() -> None:
    assert cost.EMBEDDING_PRICE_PER_1M == 0.02
    assert "verify" in cost.PRICES_NOTE


@pytest.mark.parametrize(
    "avg,chunk,overlap,expected",
    [
        (0, 250, 40, 0),
        (100, 250, 40, 1),
        (250, 250, 40, 1),
        (251, 250, 40, 2),
        (1500, 250, 40, 7),
        (1000, 250, 0, 4),
    ],
)
def test_chunks_per_doc(avg: int, chunk: int, overlap: int, expected: int) -> None:
    assert chunks_per_doc(avg, chunk, overlap) == expected


@pytest.mark.parametrize("chunk,overlap", [(0, 0), (100, 100), (100, -1)])
def test_chunks_per_doc_rejects_bad_input(chunk: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunks_per_doc(1000, chunk, overlap)


def test_vector_bytes() -> None:
    assert vector_bytes(1536) == 6152
    assert vector_bytes(384) == 1544


def test_one_time_embedding_cost_math() -> None:
    # 10k docs x 7 chunks x 250 tokens = 17.5M tokens -> $0.35
    e = estimate(CostInputs(documents=10_000))
    assert e.chunks == 70_000
    assert e.embed_tokens == 17_500_000
    assert e.one_time_embedding_usd == pytest.approx(0.35)


def test_compute_and_storage_for_b1ms_full_month() -> None:
    e = estimate(CostInputs(documents=0, queries_per_month=0, monthly_churn=0))
    assert e.monthly_compute_usd == pytest.approx(730 * 0.017, abs=0.01)
    assert e.monthly_storage_usd == pytest.approx(32 * 0.115, abs=0.01)
    assert e.monthly_total_usd == pytest.approx(
        e.monthly_compute_usd + e.monthly_storage_usd, abs=0.01
    )


def test_stopping_the_server_cuts_compute_not_storage() -> None:
    full = estimate(CostInputs(documents=0, hours_per_month=730))
    part = estimate(CostInputs(documents=0, hours_per_month=100))
    assert part.monthly_compute_usd < full.monthly_compute_usd
    assert part.monthly_storage_usd == full.monthly_storage_usd


def test_free_tier_zeroes_b1ms_compute_and_storage() -> None:
    e = estimate(CostInputs(documents=1000, free_tier=True, queries_per_month=0))
    assert e.monthly_compute_usd == 0
    assert e.monthly_storage_usd == 0


def test_free_tier_does_not_apply_to_general_purpose() -> None:
    e = estimate(CostInputs(documents=0, sku="Standard_D2ds_v5", free_tier=True))
    assert e.monthly_compute_usd > 100


def test_chat_cost_scales_with_queries() -> None:
    a = estimate(CostInputs(documents=0, queries_per_month=1000))
    b = estimate(CostInputs(documents=0, queries_per_month=2000))
    assert b.monthly_chat_usd == pytest.approx(2 * a.monthly_chat_usd, abs=0.01)
    # 1000 x (2500 in @ 0.40/M + 300 out @ 1.60/M) = 1.00 + 0.48
    assert a.monthly_chat_usd == pytest.approx(1.48, abs=0.01)


def test_big_corpus_does_not_fit_b1ms_memory() -> None:
    small = estimate(CostInputs(documents=1_000))
    big = estimate(CostInputs(documents=100_000))
    assert small.fits_in_memory
    assert not big.fits_in_memory
    assert big.hnsw_index_gib > small.hnsw_index_gib


def test_unknown_sku_and_negative_docs_rejected() -> None:
    with pytest.raises(ValueError, match="unknown SKU"):
        estimate(CostInputs(documents=1, sku="Standard_X"))
    with pytest.raises(ValueError):
        estimate(CostInputs(documents=-1))


def test_estimate_many_and_markdown() -> None:
    rows = estimate_many([100, 1000], sku="Standard_B2s")
    assert [r.documents for r in rows] == [100, 1000]
    md = cost.to_markdown(rows)
    assert md.count("\n") == 4  # header, separator, 2 rows
    assert "| 1,000 |" in md
    assert rows[0].to_dict()["sku"] == "Standard_B2s"


@pytest.mark.parametrize(
    "rows,dims,measured_mib",
    [
        # Measured with `pgrag bench` (pgvector 0.8.0, m=16), see docs/bench-local.md.
        (100_000, 1536, 781.3),
        (20_000, 384, 39.1),
    ],
)
def test_hnsw_size_model_matches_measured_index_sizes(
    rows: int, dims: int, measured_mib: float
) -> None:
    estimated_mib = rows * cost.hnsw_bytes_per_row(dims, 16) / 1024**2
    assert estimated_mib == pytest.approx(measured_mib, rel=0.05)
