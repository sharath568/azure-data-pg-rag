// pgrag: lowest-cost Azure setup for "RAG without a second database".
//
// Creates, in the target resource group:
//   * Azure Database for PostgreSQL Flexible Server, Burstable Standard_B1ms,
//     32 GiB storage, PostgreSQL 16, no HA, no geo-redundant backup
//   * azure.extensions allow-list: VECTOR, PG_DISKANN, AZURE_AI
//   * a firewall rule for one client IP and a `pgrag` database
//   * an Azure OpenAI account with two pay-per-token deployments:
//     text-embedding-3-small and gpt-4.1-mini
//   * a monthly budget on the resource group with e-mail alerts at 50/80/100%
//
// Deploy with scripts/up.sh, or:
//   az deployment group create -g <rg> -f infra/main.bicep \
//     -p clientIp=<your ip> adminPassword=<secret> budgetEmail=<you@example.com>
//
// Prices, SKU availability and model versions change. Check infra/README.md.

targetScope = 'resourceGroup'

@description('Region for the PostgreSQL server and the budget scope.')
param location string = resourceGroup().location

@description('Region for Azure OpenAI. Not every region offers every model; see infra/README.md.')
param openAiLocation string = location

@description('Globally unique name for the PostgreSQL server.')
@minLength(3)
@maxLength(63)
param serverName string = 'pgrag-${uniqueString(resourceGroup().id)}'

@description('Administrator login for PostgreSQL.')
param adminLogin string = 'pgragadmin'

@description('Administrator password for PostgreSQL.')
@secure()
@minLength(12)
param adminPassword string

@description('Your public IP address, allowed through the server firewall.')
param clientIp string

@description('Compute size. Standard_B1ms is the free-account eligible size.')
@allowed([
  'Standard_B1ms'
  'Standard_B2s'
  'Standard_D2ds_v5'
  'Standard_D4ds_v5'
])
param skuName string = 'Standard_B1ms'

@description('Storage in GiB. 32 is the smallest size and is included in the free account.')
@allowed([32, 64, 128])
param storageSizeGB int = 32

@description('Name of the application database.')
param databaseName string = 'pgrag'

@description('Globally unique name (and custom subdomain) for the Azure OpenAI account.')
param openAiName string = 'pgrag-aoai-${uniqueString(resourceGroup().id)}'

@description('Deploy the Azure OpenAI account and model deployments.')
param deployOpenAi bool = true

@description('Embedding model deployment SKU. Standard and GlobalStandard are both pay-per-token.')
@allowed(['Standard', 'GlobalStandard'])
param embeddingDeploymentSku string = 'Standard'

@description('Chat model deployment SKU. If Standard is not offered for gpt-4.1-mini in your region, use GlobalStandard.')
@allowed(['Standard', 'GlobalStandard'])
param chatDeploymentSku string = 'Standard'

@description('Embedding model version.')
param embeddingModelVersion string = '1'

@description('Chat model version.')
param chatModelVersion string = '2025-04-14'

@description('Rate limit for the embedding deployment, in thousands of tokens per minute. This caps throughput, not cost.')
@minValue(1)
param embeddingCapacityK int = 30

@description('Rate limit for the chat deployment, in thousands of tokens per minute.')
@minValue(1)
param chatCapacityK int = 10

@description('Monthly budget for this resource group, in your billing currency.')
@minValue(1)
param monthlyBudget int = 10

@description('E-mail address that receives budget alerts.')
param budgetEmail string

@description('First day of the budget period (must be the first of a month). Defaults to this month.')
param budgetStartDate string = utcNow('yyyy-MM-01')

var tags = {
  project: 'pgrag'
  purpose: 'community-demo'
}

// ---------------------------------------------------------------------------
// PostgreSQL Flexible Server
// ---------------------------------------------------------------------------

resource server 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' = {
  name: serverName
  location: location
  tags: tags
  sku: {
    name: skuName
    tier: startsWith(skuName, 'Standard_B') ? 'Burstable' : 'GeneralPurpose'
  }
  properties: {
    version: '16'
    administratorLogin: adminLogin
    administratorLoginPassword: adminPassword
    storage: {
      storageSizeGB: storageSizeGB
      autoGrow: 'Disabled'
    }
    backup: {
      backupRetentionDays: 7
      geoRedundantBackup: 'Disabled'
    }
    highAvailability: {
      mode: 'Disabled'
    }
    network: {
      publicNetworkAccess: 'Enabled'
    }
    authConfig: {
      activeDirectoryAuth: 'Disabled'
      passwordAuth: 'Enabled'
    }
  }
}

// Allow-list the extensions pgrag uses. CREATE EXTENSION fails for anything
// not on this list. pg_diskann availability depends on region and service
// version; if the deployment rejects PG_DISKANN, remove it here.
resource extensions 'Microsoft.DBforPostgreSQL/flexibleServers/configurations@2024-08-01' = {
  parent: server
  name: 'azure.extensions'
  properties: {
    value: 'VECTOR,PG_DISKANN,AZURE_AI'
    source: 'user-override'
  }
}

resource firewall 'Microsoft.DBforPostgreSQL/flexibleServers/firewallRules@2024-08-01' = {
  parent: server
  name: 'client-ip'
  properties: {
    startIpAddress: clientIp
    endIpAddress: clientIp
  }
  dependsOn: [
    extensions // server child updates are applied one at a time
  ]
}

resource database 'Microsoft.DBforPostgreSQL/flexibleServers/databases@2024-08-01' = {
  parent: server
  name: databaseName
  properties: {
    charset: 'UTF8'
    collation: 'en_US.utf8'
  }
  dependsOn: [
    firewall
  ]
}

// ---------------------------------------------------------------------------
// Azure OpenAI (pay per token)
// ---------------------------------------------------------------------------

resource openAi 'Microsoft.CognitiveServices/accounts@2024-10-01' = if (deployOpenAi) {
  name: openAiName
  location: openAiLocation
  tags: tags
  kind: 'OpenAI'
  sku: {
    name: 'S0'
  }
  properties: {
    customSubDomainName: openAiName
    publicNetworkAccess: 'Enabled'
  }
}

resource embeddingDeployment 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = if (deployOpenAi) {
  parent: openAi
  name: 'text-embedding-3-small'
  sku: {
    name: embeddingDeploymentSku
    capacity: embeddingCapacityK
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: 'text-embedding-3-small'
      version: embeddingModelVersion
    }
  }
}

resource chatDeployment 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = if (deployOpenAi) {
  parent: openAi
  name: 'gpt-4.1-mini'
  sku: {
    name: chatDeploymentSku
    capacity: chatCapacityK
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: 'gpt-4.1-mini'
      version: chatModelVersion
    }
  }
  dependsOn: [
    embeddingDeployment // deployments on one account must be created one at a time
  ]
}

// ---------------------------------------------------------------------------
// Budget with alerts
// ---------------------------------------------------------------------------

resource budget 'Microsoft.Consumption/budgets@2023-11-01' = {
  name: 'pgrag-monthly-budget'
  properties: {
    category: 'Cost'
    amount: monthlyBudget
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: budgetStartDate
    }
    notifications: {
      actual50: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 50
        thresholdType: 'Actual'
        contactEmails: [budgetEmail]
      }
      actual80: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 80
        thresholdType: 'Actual'
        contactEmails: [budgetEmail]
      }
      actual100: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        thresholdType: 'Actual'
        contactEmails: [budgetEmail]
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Outputs (no secrets)
// ---------------------------------------------------------------------------

output serverName string = server.name
output serverFqdn string = server.properties.fullyQualifiedDomainName
output databaseName string = database.name
output dsnTemplate string = 'postgresql://${adminLogin}:<password>@${server.properties.fullyQualifiedDomainName}:5432/${databaseName}?sslmode=require'
output openAiEndpoint string = deployOpenAi ? openAi!.properties.endpoint : ''
output openAiName string = deployOpenAi ? openAi.name : ''
output embeddingDeploymentName string = deployOpenAi ? embeddingDeployment.name : ''
output chatDeploymentName string = deployOpenAi ? chatDeployment.name : ''
