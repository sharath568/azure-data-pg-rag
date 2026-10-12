# Azure infrastructure (lowest-cost setup)

`main.bicep` deploys the smallest setup that runs everything in this repo:

| Resource | Setting | Why |
|---|---|---|
| Azure Database for PostgreSQL Flexible Server | Burstable **Standard_B1ms** (1 vCore, 2 GiB RAM), PostgreSQL 16 | Cheapest compute; eligible for the Azure free account |
| Storage | 32 GiB, auto-grow off | Smallest size; included in the free account |
| High availability / geo backup | Off | Not needed for a demo, and both cost extra |
| `azure.extensions` server parameter | `VECTOR,PG_DISKANN,AZURE_AI` | `CREATE EXTENSION` only works for allow-listed extensions |
| Firewall rule | One client IP (`clientIp` parameter) | No open-to-the-world access |
| Database | `pgrag` | |
| Azure OpenAI | `text-embedding-3-small` and `gpt-4.1-mini` deployments, pay per token | No fixed monthly cost; you pay only for tokens |
| Budget | `monthlyBudget` (default 10) on the resource group, e-mail alerts at 50 / 80 / 100 % of actual spend | So a forgotten server does not become a surprise |

## Deploy

You need the Azure CLI (`az login` done) and a subscription.

```bash
BUDGET_EMAIL=you@example.com ./scripts/up.sh
cp .env.azure .env
pgrag init --diskann
pgrag ingest examples/docs
pgrag ask "how do I keep costs low?"
```

`up.sh` creates the resource group (`pgrag-rg` in `eastus2` unless you set
`RG` / `LOCATION`), detects your public IP, generates an admin password,
deploys the template and writes `.env.azure` (mode 600, git-ignored) with
the connection string and Azure OpenAI key.

Or deploy the template yourself:

```bash
az group create -n pgrag-rg -l eastus2
az deployment group create -g pgrag-rg -f infra/main.bicep \
  -p clientIp=$(curl -s https://api.ipify.org) \
     adminPassword='<a strong password>' \
     budgetEmail=you@example.com
```

## Keep it cheap

**Stop the server when you are not using it.** Compute is billed per hour
while the server runs. A stopped server costs only storage.

```bash
./scripts/stop.sh      # az postgres flexible-server stop  -g pgrag-rg -n <server>
./scripts/start.sh     # az postgres flexible-server start -g pgrag-rg -n <server>
```

Azure starts a stopped Flexible Server again automatically after 7 days, so
stopping is a habit, not a one-time switch.

**Delete everything when you are done.** This is the only way to get to zero:

```bash
./scripts/down.sh      # az group delete --name pgrag-rg --yes --no-wait
```

**Free account.** At the time of writing the Azure free account includes, for
12 months, 750 hours per month of a Burstable B1ms Flexible Server plus
32 GiB of storage. One B1ms server running all month fits inside 750 hours.
Check the current offer terms before relying on this.

**Azure OpenAI is pay per token.** Ingesting the sample docs is a couple of
thousand tokens. `pgrag cost` gives rough numbers for bigger corpora.

**The budget is an alert, not a cap.** Azure budgets send e-mails; they do
not stop resources. Act on the 50 % mail.

## B1ms is too small for the big benchmark

B1ms has 2 GiB of RAM in total. That is fine for the sample docs and for a
few thousand real chunks. It is not enough for a 100k x 1536-dim HNSW
benchmark:

- In the local sandbox run ([docs/bench-local.md](../docs/bench-local.md)),
  100,000 x 1536-dim vectors gave a **781 MiB HNSW index** on top of a
  **796 MiB table**. Neither fits comfortably in cache next to Postgres and
  the OS on a 2 GiB machine.
- The build took about 2 minutes on 2 vCPUs with
  `maintenance_work_mem=2GB`. HNSW builds slow down a lot once the graph no
  longer fits in `maintenance_work_mem`, and you cannot give a 2 GiB box that
  much.

For the benchmark, temporarily use a **General Purpose Standard_D2ds_v5
(8 GiB) or Standard_D4ds_v5 (16 GiB)** for a couple of hours, paid from the
free-account credit, then delete it:

```bash
SKU=Standard_D4ds_v5 RG=pgrag-bench-rg BUDGET_EMAIL=you@example.com DEPLOY_OPENAI=false ./scripts/up.sh
cp .env.azure .env
pgrag bench -n 100000 --dims 1536 --maintenance-work-mem 4GB --out docs/bench/azure-d4ds-100k-1536
RG=pgrag-bench-rg ./scripts/down.sh
```

General Purpose compute is roughly ten to twenty times the hourly price of
B1ms (see `pgrag cost --sku Standard_D4ds_v5`), so do not leave it running.

I ran exactly this on 2026-10-11 in `centralus` (`LOCATION=centralus`; my
Free Trial subscription can't create Flexible Server HA or replicas in
`eastus2`, see the pghadr repo). Deploy plus two full bench runs took about
35 minutes of D4ds_v5 time, roughly $0.25 at the reference price. Results:
[README](../README.md#on-azure-2026-10-11).

## Things to double-check before you deploy

These change over time and I could not verify all of them from here:

- **pg_diskann availability.** DiskANN on Flexible Server has been in
  preview and is rolling out by region. If the deployment rejects
  `PG_DISKANN` in `azure.extensions`, remove it from `main.bicep`; pgrag's
  DiskANN migration skips itself when the extension is missing.
  In `centralus` it was there (pg_diskann 0.6.5). Its query-time setting is
  `diskann.l_value_is` (default 100), and it only exists once the library is
  loaded in the session, which happens when the session first uses or builds
  a DiskANN index. `LOAD 'pg_diskann'` is not allowed on Flexible Server.
- **Model and SKU availability.** Not every region offers
  `gpt-4.1-mini` (version `2025-04-14`) or `text-embedding-3-small` (version
  `1`) with the `Standard` (regional) deployment type. If the deployment
  fails, try `CHAT_SKU=GlobalStandard` (also pay per token, data may be
  processed in another region) or set `OPENAI_LOCATION` to a region that has
  the model.
- **API versions.** The template uses `2024-08-01` for PostgreSQL,
  `2024-10-01` for Cognitive Services and `2023-11-01` for budgets. They
  compile with Bicep 0.48 and lint clean. The first real deploy
  (2026-10-11) failed on the `azure.extensions` configuration:
  `source: 'user-defined'` is not a valid value ("Invalid value given for
  parameter Source"); it is now `user-override`, and the deploy succeeds.
- **Prices.** Every price mentioned in this repo is a reference value. Use
  the [Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/).

## Security notes

- Password auth with a generated password, firewall limited to one IP,
  `sslmode=require` in the DSN. For anything beyond a demo, switch to
  Microsoft Entra ID auth and private networking.
- The Azure OpenAI key is written to `.env.azure` on your machine only.
  Rotate it with `az cognitiveservices account keys regenerate` when done.
