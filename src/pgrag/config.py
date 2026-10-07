"""Configuration from environment variables (and an optional ``.env`` file).

Everything has a sensible local default so ``docker compose up`` plus
``pgrag init`` works with no configuration at all. Azure OpenAI settings are
only needed for the ``azure`` embedding provider and for ``pgrag ask``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5432/pgrag"
DEFAULT_API_VERSION = "2024-10-21"
VALID_PROVIDERS = ("hash", "azure")
MAX_VECTOR_DIMS = 16000
MAX_HNSW_DIMS = 2000


class ConfigError(ValueError):
    """Raised when configuration values are missing or invalid."""


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc


def _str(env: Mapping[str, str], key: str, default: str | None = None) -> str | None:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for pgrag.

    Attributes mirror the environment variables documented in ``.env.example``.
    """

    dsn: str = DEFAULT_DSN
    embed_provider: str = "hash"
    embed_dims: int = 1536
    chunk_size: int = 1000
    chunk_overlap: int = 150
    azure_endpoint: str | None = None
    azure_api_key: str | None = None
    azure_api_version: str = DEFAULT_API_VERSION
    azure_embed_deployment: str = "text-embedding-3-small"
    azure_chat_deployment: str = "gpt-4.1-mini"

    def __post_init__(self) -> None:
        if self.embed_provider not in VALID_PROVIDERS:
            raise ConfigError(
                f"PGRAG_EMBED_PROVIDER must be one of {VALID_PROVIDERS}, "
                f"got {self.embed_provider!r}"
            )
        validate_dims(self.embed_dims)
        if self.chunk_size < 100:
            raise ConfigError("PGRAG_CHUNK_SIZE must be at least 100 characters")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("PGRAG_CHUNK_OVERLAP must be >= 0 and smaller than chunk size")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from a mapping (defaults to ``os.environ``)."""
        env = os.environ if env is None else env
        return cls(
            dsn=_str(env, "PGRAG_DSN", DEFAULT_DSN) or DEFAULT_DSN,
            embed_provider=(_str(env, "PGRAG_EMBED_PROVIDER", "hash") or "hash").lower(),
            embed_dims=_int(env, "PGRAG_EMBED_DIMS", 1536),
            chunk_size=_int(env, "PGRAG_CHUNK_SIZE", 1000),
            chunk_overlap=_int(env, "PGRAG_CHUNK_OVERLAP", 150),
            azure_endpoint=_str(env, "AZURE_OPENAI_ENDPOINT"),
            azure_api_key=_str(env, "AZURE_OPENAI_API_KEY"),
            azure_api_version=_str(env, "AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION)
            or DEFAULT_API_VERSION,
            azure_embed_deployment=_str(
                env, "AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-small"
            )
            or "text-embedding-3-small",
            azure_chat_deployment=_str(env, "AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1-mini")
            or "gpt-4.1-mini",
        )

    @property
    def has_azure_credentials(self) -> bool:
        """True when an Azure OpenAI endpoint and key are both set."""
        return bool(self.azure_endpoint and self.azure_api_key)

    @property
    def has_azure_chat(self) -> bool:
        """True when everything ``pgrag ask`` needs is configured."""
        return self.has_azure_credentials and bool(self.azure_chat_deployment)

    def redacted(self) -> dict[str, object]:
        """Settings as a dict with secrets masked, safe to print or log."""
        return {
            "dsn": redact_dsn(self.dsn),
            "embed_provider": self.embed_provider,
            "embed_dims": self.embed_dims,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "azure_endpoint": self.azure_endpoint,
            "azure_api_key": "***" if self.azure_api_key else None,
            "azure_api_version": self.azure_api_version,
            "azure_embed_deployment": self.azure_embed_deployment,
            "azure_chat_deployment": self.azure_chat_deployment,
        }


def validate_dims(dims: int) -> int:
    """Check an embedding dimension is something pgvector can store."""
    if not isinstance(dims, int) or isinstance(dims, bool):
        raise ConfigError(f"embedding dims must be an int, got {type(dims).__name__}")
    if not 1 <= dims <= MAX_VECTOR_DIMS:
        raise ConfigError(f"embedding dims must be between 1 and {MAX_VECTOR_DIMS}, got {dims}")
    return dims


def redact_dsn(dsn: str) -> str:
    """Mask the password in a libpq URL or key/value DSN."""
    if "://" in dsn and "@" in dsn:
        scheme, rest = dsn.split("://", 1)
        creds, host = rest.rsplit("@", 1)
        if ":" in creds:
            user = creds.split(":", 1)[0]
            return f"{scheme}://{user}:***@{host}"
        return dsn
    parts = []
    for token in dsn.split():
        if token.lower().startswith("password="):
            parts.append("password=***")
        else:
            parts.append(token)
    return " ".join(parts)


def load_dotenv(path: str | Path = ".env", environ: MutableMapping[str, str] | None = None) -> int:
    """Load ``KEY=value`` lines from a ``.env`` file without overriding existing vars.

    A tiny loader so pgrag does not need python-dotenv. Supports comments,
    blank lines, ``export KEY=value`` and single or double quoted values.
    Returns the number of variables set.
    """
    environ = os.environ if environ is None else environ
    file = Path(path)
    if not file.is_file():
        return 0
    count = 0
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and key not in environ:
            environ[key] = value
            count += 1
    return count
