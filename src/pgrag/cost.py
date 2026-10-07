"""Back-of-the-envelope monthly cost for running pgrag on Azure.

IMPORTANT: the prices below are reference list prices (USD, pay-as-you-go,
East US region) written into the code as constants. Azure prices change and
differ by region, currency and agreement. Always check the Azure pricing
calculator before you trust a number from here:
https://azure.microsoft.com/pricing/calculator/

The storage-size model is an estimate too: it assumes float32 vectors, about
4 characters per token, and a rough HNSW overhead. ``pgrag bench`` reports
real index sizes if you want to calibrate it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

HOURS_PER_MONTH = 730
PRICES_NOTE = (
    "Reference list prices (USD, pay-as-you-go, East US). Prices change and vary by region: "
    "verify at https://azure.microsoft.com/pricing/calculator/ before relying on them."
)

# Azure OpenAI, USD per 1M tokens.
EMBEDDING_PRICE_PER_1M = 0.02  # text-embedding-3-small
CHAT_INPUT_PRICE_PER_1M = 0.40  # gpt-4.1-mini input
CHAT_OUTPUT_PRICE_PER_1M = 1.60  # gpt-4.1-mini output

# Flexible Server storage (Premium SSD), USD per GiB-month.
STORAGE_PRICE_PER_GIB_MONTH = 0.115


@dataclass(frozen=True)
class Sku:
    """A Flexible Server compute size."""

    name: str
    tier: str
    vcores: int
    memory_gib: float
    hourly_usd: float
    free_tier_eligible: bool = False


# Approximate hourly compute prices. Verify before use.
SKUS: dict[str, Sku] = {
    s.name: s
    for s in (
        Sku("Standard_B1ms", "Burstable", 1, 2, 0.017, free_tier_eligible=True),
        Sku("Standard_B2s", "Burstable", 2, 4, 0.068),
        Sku("Standard_D2ds_v5", "GeneralPurpose", 2, 8, 0.178),
        Sku("Standard_D4ds_v5", "GeneralPurpose", 4, 16, 0.356),
    )
}

# Azure free account: 750 hours/month of B1ms plus 32 GiB storage for 12 months.
FREE_TIER_HOURS = 750
FREE_TIER_STORAGE_GIB = 32


@dataclass(frozen=True)
class CostInputs:
    """Assumptions behind one estimate."""

    documents: int
    avg_tokens_per_doc: int = 1500
    chunk_tokens: int = 250
    overlap_tokens: int = 40
    dims: int = 1536
    sku: str = "Standard_B1ms"
    storage_gib: int = 32
    hours_per_month: float = HOURS_PER_MONTH
    queries_per_month: int = 1000
    query_tokens: int = 20
    chat_input_tokens: int = 2500
    chat_output_tokens: int = 300
    hnsw_m: int = 16
    free_tier: bool = False
    monthly_churn: float = 0.05


@dataclass(frozen=True)
class CostEstimate:
    """Result of :func:`estimate`. All money in USD."""

    documents: int
    chunks: int
    embed_tokens: int
    one_time_embedding_usd: float
    monthly_reembed_usd: float
    monthly_compute_usd: float
    monthly_storage_usd: float
    monthly_query_embedding_usd: float
    monthly_chat_usd: float
    monthly_total_usd: float
    data_size_gib: float
    hnsw_index_gib: float
    fits_in_memory: bool
    fits_in_storage: bool
    sku: str

    def to_dict(self) -> dict[str, object]:
        """Plain dict for JSON output."""
        return asdict(self)


def chunks_per_doc(avg_tokens: int, chunk_tokens: int, overlap_tokens: int) -> int:
    """How many chunks a document of ``avg_tokens`` turns into."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("overlap_tokens must be in [0, chunk_tokens)")
    if avg_tokens <= 0:
        return 0
    if avg_tokens <= chunk_tokens:
        return 1
    stride = chunk_tokens - overlap_tokens
    return 1 + math.ceil((avg_tokens - chunk_tokens) / stride)


def vector_bytes(dims: int) -> int:
    """On-disk size of one pgvector ``vector(dims)`` value (float32 + 8 byte header)."""
    return 4 * dims + 8


PAGE_BYTES = 8192
_PAGE_USABLE = 8160  # page minus header


def hnsw_bytes_per_row(dims: int, m: int = 16) -> int:
    """Estimated HNSW index bytes per row, page-aware.

    pgvector stores each element (the vector) plus its neighbour list in 8 KB
    pages and does not split an element across pages. So a 1536-dim element
    (~6.4 KB with neighbours) takes a whole page, and a 384-dim one (~1.8 KB)
    shares a page with three others. Calibrated against ``pgrag bench``:
    100k x 1536 measured 781.3 MiB (8192 B/row), 20k x 384 measured 39.1 MiB
    (~2050 B/row) with pgvector 0.8.0, m=16.
    """
    neighbour_tid_bytes = 6
    raw = vector_bytes(dims) + 2 * m * neighbour_tid_bytes + 64
    if raw >= _PAGE_USABLE:
        return math.ceil(raw / _PAGE_USABLE) * PAGE_BYTES
    return PAGE_BYTES // (_PAGE_USABLE // raw)


def estimate(inputs: CostInputs) -> CostEstimate:
    """Estimate one-off and monthly cost for a corpus of ``inputs.documents`` docs."""
    if inputs.documents < 0:
        raise ValueError("documents must be >= 0")
    if inputs.sku not in SKUS:
        raise ValueError(f"unknown SKU {inputs.sku!r}; known: {', '.join(SKUS)}")
    sku = SKUS[inputs.sku]

    per_doc = chunks_per_doc(inputs.avg_tokens_per_doc, inputs.chunk_tokens, inputs.overlap_tokens)
    n_chunks = inputs.documents * per_doc
    embed_tokens = n_chunks * inputs.chunk_tokens
    one_time_embed = embed_tokens / 1_000_000 * EMBEDDING_PRICE_PER_1M
    reembed = one_time_embed * inputs.monthly_churn

    hours = max(0.0, min(float(inputs.hours_per_month), float(HOURS_PER_MONTH)))
    storage_gib = inputs.storage_gib
    if inputs.free_tier and sku.free_tier_eligible:
        billable_hours = max(0.0, hours - FREE_TIER_HOURS)
        billable_storage = max(0, storage_gib - FREE_TIER_STORAGE_GIB)
    else:
        billable_hours = hours
        billable_storage = storage_gib
    compute = billable_hours * sku.hourly_usd
    # Storage is billed whether or not the server is stopped.
    storage = billable_storage * STORAGE_PRICE_PER_GIB_MONTH

    query_embed = (
        inputs.queries_per_month * inputs.query_tokens / 1_000_000 * EMBEDDING_PRICE_PER_1M
    )
    chat = inputs.queries_per_month * (
        inputs.chat_input_tokens / 1_000_000 * CHAT_INPUT_PRICE_PER_1M
        + inputs.chat_output_tokens / 1_000_000 * CHAT_OUTPUT_PRICE_PER_1M
    )

    text_bytes = n_chunks * inputs.chunk_tokens * 4
    row_overhead = n_chunks * 64
    heap_bytes = n_chunks * vector_bytes(inputs.dims) + text_bytes + row_overhead
    # tsvector + GIN indexes are roughly the size of the text again.
    fts_bytes = text_bytes
    hnsw = n_chunks * hnsw_bytes_per_row(inputs.dims, inputs.hnsw_m)
    total_bytes = heap_bytes + fts_bytes + hnsw
    gib = 1024**3

    monthly_total = compute + storage + query_embed + chat + reembed
    return CostEstimate(
        documents=inputs.documents,
        chunks=n_chunks,
        embed_tokens=embed_tokens,
        one_time_embedding_usd=round(one_time_embed, 4),
        monthly_reembed_usd=round(reembed, 4),
        monthly_compute_usd=round(compute, 2),
        monthly_storage_usd=round(storage, 2),
        monthly_query_embedding_usd=round(query_embed, 4),
        monthly_chat_usd=round(chat, 2),
        monthly_total_usd=round(monthly_total, 2),
        data_size_gib=round(total_bytes / gib, 3),
        hnsw_index_gib=round(hnsw / gib, 3),
        # Leave about half the RAM for Postgres itself and the OS.
        fits_in_memory=hnsw <= sku.memory_gib * gib * 0.5,
        fits_in_storage=total_bytes <= storage_gib * gib * 0.8,
        sku=sku.name,
    )


def estimate_many(doc_counts: Sequence[int], **kwargs: object) -> list[CostEstimate]:
    """Run :func:`estimate` for several corpus sizes with the same assumptions."""
    return [estimate(CostInputs(documents=n, **kwargs)) for n in doc_counts]  # type: ignore[arg-type]


def to_markdown(estimates: Sequence[CostEstimate]) -> str:
    """Render estimates as a Markdown table."""
    header = (
        "| docs | chunks | one-time embed $ | compute $/mo | storage $/mo | queries $/mo "
        "| total $/mo | data GiB | HNSW GiB | HNSW fits RAM |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n"
    )
    rows = []
    for e in estimates:
        rows.append(
            f"| {e.documents:,} | {e.chunks:,} | {e.one_time_embedding_usd:.4f} "
            f"| {e.monthly_compute_usd:.2f} | {e.monthly_storage_usd:.2f} "
            f"| {e.monthly_query_embedding_usd + e.monthly_chat_usd:.2f} "
            f"| {e.monthly_total_usd:.2f} | {e.data_size_gib:.3f} | {e.hnsw_index_gib:.3f} "
            f"| {'yes' if e.fits_in_memory else 'NO'} |"
        )
    return header + "\n".join(rows) + "\n"
