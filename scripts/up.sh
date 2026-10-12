#!/usr/bin/env bash
# Deploy the low-cost pgrag environment to Azure and write .env.azure.
#
# Usage:
#   BUDGET_EMAIL=you@example.com ./scripts/up.sh
#
# Optional environment variables:
#   RG               resource group name          (default: pgrag-rg)
#   LOCATION         region for Postgres          (default: eastus2)
#   OPENAI_LOCATION  region for Azure OpenAI      (default: same as LOCATION)
#   CLIENT_IP        IP allowed through firewall  (default: auto-detect)
#   MONTHLY_BUDGET   budget amount                (default: 10)
#   SKU              Postgres compute size        (default: Standard_B1ms)
#   DEPLOY_OPENAI    true/false                   (default: true)
#   CHAT_SKU         Standard or GlobalStandard   (default: Standard)
#
# Remember: the server bills by the hour while it runs. Stop it when idle
# (scripts/stop.sh) and delete everything when done (scripts/down.sh).
set -euo pipefail

RG="${RG:-pgrag-rg}"
LOCATION="${LOCATION:-eastus2}"
OPENAI_LOCATION="${OPENAI_LOCATION:-$LOCATION}"
MONTHLY_BUDGET="${MONTHLY_BUDGET:-10}"
SKU="${SKU:-Standard_B1ms}"
DEPLOY_OPENAI="${DEPLOY_OPENAI:-true}"
CHAT_SKU="${CHAT_SKU:-Standard}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ENV="$ROOT/.env.azure"

command -v az >/dev/null || { echo "Azure CLI (az) is required: https://aka.ms/azcli" >&2; exit 1; }
: "${BUDGET_EMAIL:?set BUDGET_EMAIL to the address that should get budget alerts}"

if [[ -z "${CLIENT_IP:-}" ]]; then
  CLIENT_IP="$(curl -fsS https://api.ipify.org || true)"
  [[ -n "$CLIENT_IP" ]] || { echo "could not detect your IP; set CLIENT_IP" >&2; exit 1; }
fi

# Re-use the password from an earlier run, so a re-run doesn't reset the admin.
if [[ -z "${ADMIN_PASSWORD:-}" && -f "$OUT_ENV" ]]; then
  ADMIN_PASSWORD="$(sed -n 's/^PGRAG_ADMIN_PASSWORD=//p' "$OUT_ENV")"
fi
ADMIN_PASSWORD="${ADMIN_PASSWORD:-$(openssl rand -base64 24 | tr -dc 'A-Za-z0-9' | head -c 20)Aa1!}"

echo "Resource group : $RG ($LOCATION)"
echo "Postgres SKU   : $SKU, 32 GiB, PostgreSQL 16"
echo "Client IP      : $CLIENT_IP"
echo "Budget         : $MONTHLY_BUDGET per month, alerts to $BUDGET_EMAIL"

# Save the password before deploying: if the deployment fails half-way (the
# server exists, a child resource doesn't), you still need it.
umask 077
{
  echo "# Written by scripts/up.sh. Contains secrets; do not commit."
  echo "PGRAG_ADMIN_PASSWORD=$ADMIN_PASSWORD"
} > "$OUT_ENV"

az group create --name "$RG" --location "$LOCATION" --tags project=pgrag --output none

OUTPUTS="$(az deployment group create \
  --resource-group "$RG" \
  --name pgrag \
  --template-file "$ROOT/infra/main.bicep" \
  --parameters \
      clientIp="$CLIENT_IP" \
      adminPassword="$ADMIN_PASSWORD" \
      budgetEmail="$BUDGET_EMAIL" \
      monthlyBudget="$MONTHLY_BUDGET" \
      skuName="$SKU" \
      openAiLocation="$OPENAI_LOCATION" \
      deployOpenAi="$DEPLOY_OPENAI" \
      chatDeploymentSku="$CHAT_SKU" \
  --query properties.outputs --output json)"

out() { echo "$OUTPUTS" | python3 -c "import json,sys; print(json.load(sys.stdin)['$1']['value'])"; }

FQDN="$(out serverFqdn)"
DB="$(out databaseName)"
ADMIN="pgragadmin"
DSN="postgresql://${ADMIN}:${ADMIN_PASSWORD}@${FQDN}:5432/${DB}?sslmode=require"

{
  echo "# Written by scripts/up.sh. Contains secrets; do not commit."
  echo "PGRAG_ADMIN_PASSWORD=$ADMIN_PASSWORD"
  echo "PGRAG_DSN=$DSN"
  echo "PGRAG_EMBED_DIMS=1536"
} > "$OUT_ENV"

if [[ "$DEPLOY_OPENAI" == "true" ]]; then
  AOAI_NAME="$(out openAiName)"
  AOAI_ENDPOINT="$(out openAiEndpoint)"
  AOAI_KEY="$(az cognitiveservices account keys list -g "$RG" -n "$AOAI_NAME" --query key1 -o tsv)"
  {
    echo "PGRAG_EMBED_PROVIDER=azure"
    echo "AZURE_OPENAI_ENDPOINT=$AOAI_ENDPOINT"
    echo "AZURE_OPENAI_API_KEY=$AOAI_KEY"
    echo "AZURE_OPENAI_EMBED_DEPLOYMENT=$(out embeddingDeploymentName)"
    echo "AZURE_OPENAI_CHAT_DEPLOYMENT=$(out chatDeploymentName)"
  } >> "$OUT_ENV"
fi
chmod 600 "$OUT_ENV"

cat <<MSG

Done. Connection details are in .env.azure (mode 600, git-ignored).

Next:
  cp .env.azure .env
  pgrag init --diskann
  pgrag ingest examples/docs
  pgrag ask "how do I keep costs low?"

When you are finished for the day:  ./scripts/stop.sh
When you are finished for good:     ./scripts/down.sh
MSG
