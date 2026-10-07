"""Shared fixtures.

Integration tests run only when ``PGRAG_TEST_DSN`` points at a Postgres with
pgvector available, e.g.::

    docker compose up -d
    PGRAG_TEST_DSN=postgresql://postgres:postgres@localhost:5432/pgrag_test pytest -m integration

They drop and recreate pgrag's tables in that database, so do not point it
at anything you care about.
"""

from __future__ import annotations

import os

import pytest

TEST_DSN = os.environ.get("PGRAG_TEST_DSN")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if TEST_DSN:
        return
    skip = pytest.mark.skip(reason="set PGRAG_TEST_DSN to run integration tests")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove every pgrag / Azure OpenAI variable from the environment."""
    for key in list(os.environ):
        if key.startswith(("PGRAG_", "AZURE_OPENAI_")):
            monkeypatch.delenv(key, raising=False)
    return monkeypatch
