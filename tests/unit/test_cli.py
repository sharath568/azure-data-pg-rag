"""CLI behaviour that does not need a database."""

from __future__ import annotations

import json
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from pgrag import __version__
from pgrag.cli import EXIT_NOT_CONFIGURED, cli, parse_key_values


@pytest.fixture
def runner(clean_env: pytest.MonkeyPatch, tmp_path: Path) -> CliRunner:
    clean_env.chdir(tmp_path)  # so no stray .env is picked up
    return CliRunner()


def test_version(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--version"], obj={})
    assert result.exit_code == 0
    assert __version__ in result.output


def test_help_lists_commands(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--help"], obj={})
    assert result.exit_code == 0
    for cmd in ("init", "ingest", "search", "ask", "bench", "cost", "config"):
        assert cmd in result.output


def test_ask_refuses_gracefully_without_azure(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["ask", "what is hnsw?"], obj={})
    assert result.exit_code == EXIT_NOT_CONFIGURED
    assert "AZURE_OPENAI_ENDPOINT" in result.output
    assert "Nothing was sent anywhere" in result.output
    assert "Traceback" not in result.output


def test_cost_default_table(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["cost"], obj={})
    assert result.exit_code == 0, result.output
    assert "| 1,000 |" in result.output and "| 100,000 |" in result.output
    assert "verify at https://azure.microsoft.com/pricing/calculator/" in result.output
    assert "HNSW fits RAM" in result.output


def test_cost_json(runner: CliRunner) -> None:
    result = runner.invoke(
        cli, ["cost", "--docs", "5000", "--free-tier", "--queries", "0", "--json"], obj={}
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["estimates"][0]["documents"] == 5000
    assert data["estimates"][0]["monthly_total_usd"] == pytest.approx(
        data["estimates"][0]["monthly_reembed_usd"], abs=0.01
    )


def test_cost_rejects_unknown_sku(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["cost", "--sku", "Standard_E64"], obj={})
    assert result.exit_code != 0


def test_config_masks_secrets(runner: CliRunner, clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("AZURE_OPENAI_API_KEY", "super-secret")
    result = runner.invoke(cli, ["--dsn", "postgresql://u:pw@h/db", "config"], obj={})
    assert result.exit_code == 0
    assert "super-secret" not in result.output
    assert ":pw@" not in result.output
    assert json.loads(result.output)["embed_provider"] == "hash"


def test_env_file_is_loaded(runner: CliRunner, tmp_path: Path) -> None:
    (tmp_path / "custom.env").write_text("PGRAG_EMBED_DIMS=384\n", encoding="utf-8")
    result = runner.invoke(cli, ["--env-file", str(tmp_path / "custom.env"), "config"], obj={})
    assert result.exit_code == 0
    assert json.loads(result.output)["embed_dims"] == 384


def test_invalid_env_gives_clean_error(runner: CliRunner, clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("PGRAG_EMBED_PROVIDER", "nope")
    result = runner.invoke(cli, ["config"], obj={})
    assert result.exit_code == 1
    assert "PGRAG_EMBED_PROVIDER" in result.output


def test_search_with_unreachable_db_fails_cleanly(runner: CliRunner) -> None:
    result = runner.invoke(
        cli,
        ["--dsn", "postgresql://x:y@127.0.0.1:1/none?connect_timeout=1", "search", "q"],
        obj={},
    )
    assert result.exit_code == 1
    assert "search failed" in result.output
    assert "Traceback" not in result.output


def test_parse_key_values() -> None:
    assert parse_key_values(("team=docs", "path=a=b")) == {"team": "docs", "path": "a=b"}
    with pytest.raises(click.BadParameter):
        parse_key_values(("novalue",))
    with pytest.raises(click.BadParameter):
        parse_key_values(("=x",))
