# Keeping Azure Database for PostgreSQL costs low

Azure Database for PostgreSQL Flexible Server bills compute by the hour and storage by the GiB-month. The Burstable tier is the cheapest compute. Standard_B1ms has one vCore and 2 GiB of memory, which is plenty for a demo or a small internal tool.

You can stop a Flexible Server when you are not using it. While it is stopped you do not pay for compute, but you still pay for storage. A stopped server starts again automatically after seven days, so stopping is a habit, not a one-time switch.

To stop the server from the Azure CLI, run `az postgres flexible-server stop --resource-group <rg> --name <server>`. To start it again, use `az postgres flexible-server start` with the same arguments.

The Azure free account includes 750 hours per month of a Burstable B1ms server and 32 GB of storage for the first 12 months. One server running all month fits inside that allowance.

Set a budget on the resource group with alerts at 50, 80 and 100 percent so a forgotten server or a bigger SKU does not surprise you at the end of the month.
