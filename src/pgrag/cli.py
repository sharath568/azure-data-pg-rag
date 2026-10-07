"""``pgrag`` command line interface."""

from __future__ import annotations

import dataclasses
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import click

from pgrag import __version__
from pgrag.config import ConfigError, Settings, load_dotenv

EXIT_NOT_CONFIGURED = 2


def parse_key_values(pairs: tuple[str, ...], option: str = "--filter") -> dict[str, str]:
    """Turn ``("team=docs", "lang=en")`` into ``{"team": "docs", "lang": "en"}``."""
    out: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise click.BadParameter(f"expected key=value, got {pair!r}", param_hint=option)
        key, value = pair.split("=", 1)
        key = key.strip()
        if not key:
            raise click.BadParameter(f"empty key in {pair!r}", param_hint=option)
        out[key] = value.strip()
    return out


def _snippet(text: str, width: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _settings(ctx: click.Context) -> Settings:
    settings = ctx.obj.get("settings") if ctx.obj else None
    if settings is None:  # pragma: no cover - set in main group
        settings = Settings.from_env()
    return settings


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="pgrag")
@click.option("--dsn", envvar="PGRAG_DSN", help="Postgres connection string (or PGRAG_DSN).")
@click.option(
    "--env-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=".env",
    show_default=True,
    help="Load variables from this file if it exists (never overrides real env vars).",
)
@click.pass_context
def cli(ctx: click.Context, dsn: str | None, env_file: Path) -> None:
    """RAG inside PostgreSQL: one database for documents, vectors and full-text search."""
    load_dotenv(env_file)
    ctx.ensure_object(dict)
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc
    if dsn:
        settings = dataclasses.replace(settings, dsn=dsn)
    ctx.obj["settings"] = settings


@cli.command()
@click.option(
    "--diskann/--no-diskann",
    default=False,
    show_default=True,
    help="Also create a DiskANN index (only if pg_diskann exists, e.g. on Azure).",
)
@click.option("--hnsw/--no-hnsw", default=True, show_default=True, help="Create the HNSW index.")
@click.pass_context
def init(ctx: click.Context, diskann: bool, hnsw: bool) -> None:
    """Create extensions, tables, indexes and the hybrid search function."""
    from pgrag import db
    from pgrag.embeddings import get_embedder

    settings = _settings(ctx)
    try:
        embedder_name = get_embedder(settings).name
    except ConfigError:
        embedder_name = settings.embed_provider
    try:
        with db.connection(settings.dsn, autocommit=True) as conn:
            report = db.init_schema(
                conn, settings.embed_dims, diskann=diskann, hnsw=hnsw, embedder_name=embedder_name
            )
    except (db.SchemaError, ConfigError) as exc:
        raise click.ClickException(str(exc)) from exc
    except Exception as exc:  # psycopg errors, connection refused, ...
        raise click.ClickException(f"init failed: {exc}") from exc

    click.echo(f"pgvector {report.pgvector_version}; vector({settings.embed_dims})")
    for name in report.applied:
        click.echo(f"  applied {name}")
    for notice in report.notices:
        click.echo(f"  notice: {notice}")
    if diskann:
        click.echo(f"  DiskANN index: {'created' if report.diskann_index else 'skipped'}")
    click.echo("ready.")


@cli.command()
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--meta", "meta", multiple=True, help="Metadata key=value added to every chunk.")
@click.option("--force", is_flag=True, help="Re-embed files even if unchanged.")
@click.option("--prune", is_flag=True, help="Delete documents no longer present under PATH.")
@click.option("--chunk-size", type=int, default=None, help="Characters per chunk.")
@click.option("--overlap", type=int, default=None, help="Characters shared between chunks.")
@click.option("-q", "--quiet", is_flag=True, help="Only print the summary.")
@click.pass_context
def ingest(
    ctx: click.Context,
    path: Path,
    meta: tuple[str, ...],
    force: bool,
    prune: bool,
    chunk_size: int | None,
    overlap: int | None,
    quiet: bool,
) -> None:
    """Chunk, embed and store .md / .txt files from PATH."""
    from pgrag import db
    from pgrag.embeddings import EmbeddingError, get_embedder
    from pgrag.ingest import ingest_path

    settings = _settings(ctx)
    extra = parse_key_values(meta, "--meta")
    try:
        embedder = get_embedder(settings)
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc
    try:
        with db.connection(settings.dsn, autocommit=True) as conn:
            report = ingest_path(
                conn,
                path,
                embedder,
                chunk_size=chunk_size or settings.chunk_size,
                overlap=settings.chunk_overlap if overlap is None else overlap,
                extra_metadata=extra,
                force=force,
                prune=prune,
                progress=None if quiet else click.echo,
            )
            totals = db.counts(conn)
    except (EmbeddingError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    except Exception as exc:
        raise click.ClickException(f"ingest failed: {exc}") from exc

    click.echo(
        f"{report.files_seen} files: {report.files_ingested} ingested, "
        f"{report.files_unchanged} unchanged, {report.files_empty} empty"
        + (f", {report.files_deleted} pruned" if prune else "")
        + f". {report.chunks_written} chunks written (~{report.tokens_embedded:,} tokens) "
        f"with {embedder.name}. Totals: {totals['documents']} docs, {totals['chunks']} chunks."
    )


def _run_search(
    settings: Settings,
    query: str,
    mode: str,
    k: int,
    filters: dict[str, str],
    ef_search: int | None,
    match: str = "all",
) -> list[Any]:
    from pgrag import db
    from pgrag.embeddings import get_embedder

    with db.connection(settings.dsn, autocommit=True) as conn:
        if mode == "fts":
            return db.search_fts(conn, query, k=k, filters=filters, match=match)  # type: ignore[arg-type]
        embedder = get_embedder(settings)
        qvec = embedder.embed([query])[0]
        if mode == "vector":
            return db.search_vector(conn, qvec, k=k, filters=filters, ef_search=ef_search)
        return db.search_hybrid(conn, query, qvec, k=k, filters=filters, ef_search=ef_search)


@cli.command()
@click.argument("query")
@click.option(
    "--mode",
    type=click.Choice(["vector", "fts", "hybrid"]),
    default="hybrid",
    show_default=True,
)
@click.option("-k", "k", type=click.IntRange(1, 100), default=5, show_default=True)
@click.option("--filter", "filters", multiple=True, help="Metadata key=value (repeatable).")
@click.option("--ef-search", type=click.IntRange(1, 1000), default=None, help="hnsw.ef_search.")
@click.option(
    "--match",
    type=click.Choice(["all", "any"]),
    default="all",
    show_default=True,
    help="fts mode only: require all words (web-search syntax) or any word.",
)
@click.option("--json", "as_json", is_flag=True, help="Print JSON instead of a table.")
@click.pass_context
def search(
    ctx: click.Context,
    query: str,
    mode: str,
    k: int,
    filters: tuple[str, ...],
    ef_search: int | None,
    match: str,
    as_json: bool,
) -> None:
    """Search the ingested chunks."""
    settings = _settings(ctx)
    try:
        results = _run_search(settings, query, mode, k, parse_key_values(filters), ef_search, match)
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc
    except Exception as exc:
        raise click.ClickException(f"search failed: {exc}") from exc

    if as_json:
        click.echo(json.dumps([r.to_dict() for r in results], indent=2))
        return
    if not results:
        click.echo("no results.")
        return
    for i, r in enumerate(results, start=1):
        ranks = ""
        if mode == "hybrid":
            ranks = f"  (vector #{r.vector_rank or '-'}, fts #{r.fts_rank or '-'})"
        click.echo(f"{i}. [{r.score:.4f}] {r.source}{ranks}")
        click.echo(textwrap.indent(_snippet(r.content), "   "))


@cli.command()
@click.argument("question")
@click.option("-k", "k", type=click.IntRange(1, 20), default=5, show_default=True)
@click.option("--filter", "filters", multiple=True, help="Metadata key=value (repeatable).")
@click.option("--max-tokens", type=click.IntRange(16, 4000), default=500, show_default=True)
@click.pass_context
def ask(
    ctx: click.Context, question: str, k: int, filters: tuple[str, ...], max_tokens: int
) -> None:
    """Answer QUESTION from your documents with Azure OpenAI, with citations."""
    from pgrag.llm import AzureOpenAIChat, ChatError, answer_question, format_sources

    settings = _settings(ctx)
    if not settings.has_azure_chat:
        click.echo(
            "pgrag ask needs Azure OpenAI chat settings and they are not set:\n"
            "  AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_CHAT_DEPLOYMENT\n"
            "Nothing was sent anywhere. To see what retrieval finds without a model, run:\n"
            f'  pgrag search "{question}"',
            err=True,
        )
        ctx.exit(EXIT_NOT_CONFIGURED)

    try:
        chat = AzureOpenAIChat.from_settings(settings)
        passages = _run_search(settings, question, "hybrid", k, parse_key_values(filters), None)
        answer = answer_question(chat, question, passages, max_tokens=max_tokens)
    except (ConfigError, ChatError) as exc:
        raise click.ClickException(str(exc)) from exc
    except Exception as exc:
        raise click.ClickException(f"ask failed: {exc}") from exc

    click.echo(answer.text)
    if answer.sources:
        click.echo("\nSources:")
        for line in format_sources(answer.sources):
            click.echo(f"  {line}")
        click.echo(
            f"\n(tokens: {answer.prompt_tokens} in / {answer.completion_tokens} out)", err=True
        )


@cli.command()
@click.option("-n", "n", type=click.IntRange(100), default=20_000, show_default=True)
@click.option("--dims", type=click.IntRange(2, 2000), default=384, show_default=True)
@click.option("--queries", type=click.IntRange(10), default=200, show_default=True)
@click.option("-k", "k", type=click.IntRange(1, 100), default=10, show_default=True)
@click.option(
    "--ef-search",
    "ef_search",
    default="10,20,40,80,160",
    show_default=True,
    help="Comma-separated hnsw.ef_search values.",
)
@click.option("--m", "m", type=click.IntRange(2, 100), default=16, show_default=True)
@click.option("--ef-construction", type=click.IntRange(4, 1000), default=64, show_default=True)
@click.option("--maintenance-work-mem", default="512MB", show_default=True)
@click.option("--diskann/--no-diskann", default=None, help="Default: run if pg_diskann exists.")
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--clusters", type=click.IntRange(1), default=64, show_default=True)
@click.option(
    "--noise",
    type=click.FloatRange(0.0),
    default=1.0,
    show_default=True,
    help="Per-dimension noise around cluster centres; higher is harder.",
)
@click.option("--keep", is_flag=True, help="Keep the bench table afterwards.")
@click.option(
    "--out",
    "out",
    type=click.Path(path_type=Path),
    default=None,
    help="Write <out>.md and <out>.json.",
)
@click.pass_context
def bench(
    ctx: click.Context,
    n: int,
    dims: int,
    queries: int,
    k: int,
    ef_search: str,
    m: int,
    ef_construction: int,
    maintenance_work_mem: str,
    diskann: bool | None,
    seed: int,
    clusters: int,
    noise: float,
    keep: bool,
    out: Path | None,
) -> None:
    """Synthetic recall / latency benchmark for HNSW (and DiskANN if available)."""
    from pgrag import bench as bench_mod
    from pgrag import db

    settings = _settings(ctx)
    try:
        ef_values = [int(x) for x in ef_search.split(",") if x.strip()]
    except ValueError as exc:
        raise click.BadParameter(
            "must be comma-separated integers", param_hint="--ef-search"
        ) from exc
    try:
        with db.connection(settings.dsn, autocommit=True) as conn:
            result = bench_mod.run_benchmark(
                conn,
                n=n,
                dims=dims,
                queries=queries,
                k=k,
                ef_search=ef_values,
                m=m,
                ef_construction=ef_construction,
                maintenance_work_mem=maintenance_work_mem,
                diskann=diskann,
                seed=seed,
                clusters=clusters,
                noise=noise,
                keep=keep,
                progress=lambda msg: click.echo(msg, err=True),
            )
    except Exception as exc:
        raise click.ClickException(f"bench failed: {exc}") from exc

    md = bench_mod.to_markdown(result)
    click.echo(md)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(md, encoding="utf-8")
        out.with_suffix(".json").write_text(result.to_json() + "\n", encoding="utf-8")
        click.echo(f"wrote {out.with_suffix('.md')} and {out.with_suffix('.json')}", err=True)


@cli.command()
@click.option(
    "--docs",
    "docs",
    type=click.IntRange(0),
    multiple=True,
    help="Document counts to price (repeatable). Default: 1k, 10k, 100k.",
)
@click.option(
    "--avg-tokens",
    type=click.IntRange(1),
    default=1500,
    show_default=True,
    help="Average tokens per document.",
)
@click.option("--chunk-tokens", type=click.IntRange(16), default=250, show_default=True)
@click.option("--dims", type=click.IntRange(1, 16000), default=1536, show_default=True)
@click.option(
    "--sku",
    default="Standard_B1ms",
    show_default=True,
    type=click.Choice(["Standard_B1ms", "Standard_B2s", "Standard_D2ds_v5", "Standard_D4ds_v5"]),
)
@click.option("--storage-gib", type=click.IntRange(32), default=32, show_default=True)
@click.option(
    "--hours",
    type=click.FloatRange(0, 730),
    default=730,
    show_default=True,
    help="Hours per month the server is running (stop it when idle!).",
)
@click.option(
    "--queries",
    type=click.IntRange(0),
    default=1000,
    show_default=True,
    help="pgrag ask calls per month.",
)
@click.option("--free-tier", is_flag=True, help="Apply Azure free account B1ms allowance.")
@click.option("--json", "as_json", is_flag=True)
def cost(
    docs: tuple[int, ...],
    avg_tokens: int,
    chunk_tokens: int,
    dims: int,
    sku: str,
    storage_gib: int,
    hours: float,
    queries: int,
    free_tier: bool,
    as_json: bool,
) -> None:
    """Estimate monthly Azure cost for a corpus. Prices are constants: verify them."""
    from pgrag import cost as cost_mod

    counts = list(docs) or [1_000, 10_000, 100_000]
    try:
        estimates = cost_mod.estimate_many(
            counts,
            avg_tokens_per_doc=avg_tokens,
            chunk_tokens=chunk_tokens,
            overlap_tokens=min(40, chunk_tokens // 4),
            dims=dims,
            sku=sku,
            storage_gib=storage_gib,
            hours_per_month=hours,
            queries_per_month=queries,
            free_tier=free_tier,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(
            json.dumps(
                {"note": cost_mod.PRICES_NOTE, "estimates": [e.to_dict() for e in estimates]},
                indent=2,
            )
        )
        return
    click.echo(
        f"SKU {sku}, {hours:g} h/month, {storage_gib} GiB storage, {queries:,} asks/month"
        + (", free-account allowance applied" if free_tier else "")
    )
    click.echo()
    click.echo(cost_mod.to_markdown(estimates))
    click.echo(cost_mod.PRICES_NOTE)
    if any(not e.fits_in_memory for e in estimates):
        click.echo(
            "Heads-up: where 'HNSW fits RAM' says NO, the index will not stay in memory on "
            "this SKU and queries will slow down. Size up for that corpus, or try DiskANN."
        )


@cli.command(name="config")
@click.pass_context
def show_config(ctx: click.Context) -> None:
    """Print the effective settings (secrets masked)."""
    click.echo(json.dumps(_settings(ctx).redacted(), indent=2))


def main() -> None:
    """Console script entry point."""
    cli(obj={})


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
