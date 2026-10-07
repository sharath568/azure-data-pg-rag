from __future__ import annotations

from pathlib import Path

import pytest

from pgrag.config import (
    DEFAULT_DSN,
    ConfigError,
    Settings,
    load_dotenv,
    redact_dsn,
    validate_dims,
)


def test_defaults_need_no_environment() -> None:
    s = Settings.from_env({})
    assert s.dsn == DEFAULT_DSN
    assert s.embed_provider == "hash"
    assert s.embed_dims == 1536
    assert s.azure_embed_deployment == "text-embedding-3-small"
    assert s.azure_chat_deployment == "gpt-4.1-mini"
    assert not s.has_azure_credentials
    assert not s.has_azure_chat


def test_reads_values_from_env() -> None:
    s = Settings.from_env(
        {
            "PGRAG_DSN": "postgresql://u:p@h:5432/db",
            "PGRAG_EMBED_PROVIDER": "AZURE",
            "PGRAG_EMBED_DIMS": "512",
            "PGRAG_CHUNK_SIZE": "800",
            "PGRAG_CHUNK_OVERLAP": "100",
            "AZURE_OPENAI_ENDPOINT": "https://x.openai.azure.com/",
            "AZURE_OPENAI_API_KEY": "secret",
        }
    )
    assert s.embed_provider == "azure"
    assert (s.embed_dims, s.chunk_size, s.chunk_overlap) == (512, 800, 100)
    assert s.has_azure_credentials and s.has_azure_chat


def test_blank_values_fall_back_to_defaults() -> None:
    s = Settings.from_env({"PGRAG_EMBED_DIMS": "  ", "AZURE_OPENAI_API_KEY": ""})
    assert s.embed_dims == 1536
    assert s.azure_api_key is None


@pytest.mark.parametrize(
    "env",
    [
        {"PGRAG_EMBED_PROVIDER": "openai"},
        {"PGRAG_EMBED_DIMS": "abc"},
        {"PGRAG_EMBED_DIMS": "0"},
        {"PGRAG_EMBED_DIMS": "20000"},
        {"PGRAG_CHUNK_SIZE": "50"},
        {"PGRAG_CHUNK_SIZE": "500", "PGRAG_CHUNK_OVERLAP": "500"},
    ],
)
def test_invalid_values_raise(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        Settings.from_env(env)


def test_validate_dims_rejects_bool_and_float() -> None:
    with pytest.raises(ConfigError):
        validate_dims(True)  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        validate_dims(1.5)  # type: ignore[arg-type]
    assert validate_dims(384) == 384


@pytest.mark.parametrize(
    "dsn,expected",
    [
        (
            "postgresql://admin:hunter2@srv.postgres.database.azure.com:5432/pgrag?sslmode=require",
            "postgresql://admin:***@srv.postgres.database.azure.com:5432/pgrag?sslmode=require",
        ),
        (
            "host=localhost user=postgres password=pw dbname=x",
            "host=localhost user=postgres password=*** dbname=x",
        ),
        ("postgresql://localhost/db", "postgresql://localhost/db"),
    ],
)
def test_redact_dsn(dsn: str, expected: str) -> None:
    assert redact_dsn(dsn) == expected


def test_redacted_settings_hide_secrets() -> None:
    s = Settings.from_env({"AZURE_OPENAI_API_KEY": "k", "PGRAG_DSN": "postgresql://u:pw@h/db"})
    r = s.redacted()
    assert r["azure_api_key"] == "***"
    assert "pw" not in str(r["dsn"])


def test_load_dotenv(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n\nexport PGRAG_EMBED_DIMS=384\nAZURE_OPENAI_API_KEY='quoted value'\n"
        'PGRAG_DSN="postgresql://a@b/c"\nPGRAG_CHUNK_SIZE=900 # trailing\nnot a line\n',
        encoding="utf-8",
    )
    environ: dict[str, str] = {"PGRAG_DSN": "keep-me"}
    n = load_dotenv(env_file, environ)
    assert n == 3
    assert environ["PGRAG_EMBED_DIMS"] == "384"
    assert environ["AZURE_OPENAI_API_KEY"] == "quoted value"
    assert environ["PGRAG_DSN"] == "keep-me"
    assert environ["PGRAG_CHUNK_SIZE"] == "900"


def test_load_dotenv_missing_file_is_noop(tmp_path: Path) -> None:
    environ: dict[str, str] = {}
    assert load_dotenv(tmp_path / "nope.env", environ) == 0
    assert environ == {}
