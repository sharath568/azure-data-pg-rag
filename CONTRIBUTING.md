# Contributing

Thanks for taking a look. This is a small reference project, so the bar is
"clear, tested, cheap to run".

## Setup

```bash
docker compose up -d
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a PR

```bash
ruff check . && ruff format --check .
pytest -m "not integration"
PGRAG_TEST_DSN=postgresql://postgres:postgres@localhost:5432/pgrag_test pytest -m integration
```

CI runs the same checks on Python 3.10 to 3.12, plus the integration tests
against `pgvector/pgvector:pg16` and a `bicep build` of `infra/main.bicep`.

## Guidelines

- **No user input in SQL text.** Values go through psycopg bind parameters.
  The only templated value in the `.sql` files is `__DIMS__`, which is
  validated as an integer first.
- **SQL lives in `sql/`** as plain files a DBA can read and run with psql.
- **Keep the default path free.** Anything that calls a paid API must be
  opt-in and must fail with a clear message when it is not configured.
- **Benchmarks:** only real, reproducible numbers. Say where they came from
  (SKU, region, pgvector version, data shape) and commit the JSON from
  `pgrag bench --out`.
- **Prices** in `src/pgrag/cost.py` are reference constants. If you update
  them, say where they came from and when.
- **Tests** for new behaviour: unit tests if no database is needed, otherwise
  an integration test marked `@pytest.mark.integration`.

## Benchmarks on Azure

The most useful contribution right now is a `pgrag bench` run on Azure,
ideally including DiskANN. Put the output in `docs/bench/` and add a short
note on the setup (SKU, region, storage, pgvector and pg_diskann versions).
Then delete the resources.
