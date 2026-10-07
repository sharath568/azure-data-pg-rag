#!/usr/bin/env bash
# Start a stopped Flexible Server.
set -euo pipefail
RG="${RG:-pgrag-rg}"
NAME="${SERVER:-$(az postgres flexible-server list -g "$RG" --query '[0].name' -o tsv)}"
az postgres flexible-server start --resource-group "$RG" --name "$NAME"
echo "Started $NAME."
