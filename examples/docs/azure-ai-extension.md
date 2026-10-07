# The azure_ai extension

The `azure_ai` extension lets Azure Database for PostgreSQL call Azure OpenAI and other Azure AI services directly from SQL. It is only available on Azure.

After allow-listing `AZURE_AI` in the `azure.extensions` server parameter and running `CREATE EXTENSION azure_ai;`, you store the endpoint and key with `azure_ai.set_setting('azure_openai.endpoint', ...)` and `azure_ai.set_setting('azure_openai.subscription_key', ...)`.

Then `azure_openai.create_embeddings('<deployment>', 'some text')` returns a `real[]` that you can cast to `vector`. That makes backfills a plain `UPDATE` statement and lets a search function embed the query text inside the database.

Every call is a billable request to your Azure OpenAI deployment, so batch backfills and watch your tokens-per-minute quota.
