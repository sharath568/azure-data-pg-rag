#!/usr/bin/env bash
# Stop the Flexible Server so compute stops billing. Storage is still billed.
# Azure starts a stopped server again automatically after 7 days.
set -euo pipefail
RG="${RG:-pgrag-rg}"
NAME="${SERVER:-$(az postgres flexible-server list -g "$RG" --query '[0].name' -o tsv)}"
az postgres flexible-server stop --resource-group "$RG" --name "$NAME"
echo "Stopped $NAME. Start it again with ./scripts/start.sh"
