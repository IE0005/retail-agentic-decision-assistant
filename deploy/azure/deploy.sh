#!/usr/bin/env bash
# Deploy the API and the Streamlit app to Azure Container Apps.
#
# Prerequisites: an Azure subscription and the Azure CLI, logged in:
#     az login
#     az extension add --name containerapp --upgrade
#
# The image is built in Azure (az acr build), so Docker is not needed locally.
#
# Usage (from the repo root):
#     ACR_NAME=myuniqueregistry bash deploy/azure/deploy.sh
#
# Both apps are bring-your-own-key by default: callers send their own Anthropic
# key (the API's X-Anthropic-Api-Key header, or the Streamlit sidebar), so a
# public deployment can't spend your API credit. Set SERVER_ANTHROPIC_API_KEY
# only for a private deployment.
set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-retail-agent-rg}"
LOCATION="${LOCATION:-eastus}"
ACR_NAME="${ACR_NAME:?Set ACR_NAME to a globally unique registry name (letters and digits only)}"
ENVIRONMENT="${ENVIRONMENT:-retail-agent-env}"
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD)}"
IMAGE="${ACR_NAME}.azurecr.io/retail-agent:${IMAGE_TAG}"

echo "==> Resource group ${RESOURCE_GROUP} (${LOCATION})"
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none

echo "==> Container registry ${ACR_NAME}"
az acr create --name "$ACR_NAME" --resource-group "$RESOURCE_GROUP" --sku Basic --output none

echo "==> Building ${IMAGE} in Azure"
az acr build --registry "$ACR_NAME" --image "retail-agent:${IMAGE_TAG}" .

echo "==> Container Apps environment ${ENVIRONMENT}"
az containerapp env create --name "$ENVIRONMENT" --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION" --output none

SECRET_ARGS=()
if [[ -n "${SERVER_ANTHROPIC_API_KEY:-}" ]]; then
  SECRET_ARGS=(--secrets "anthropic-key=${SERVER_ANTHROPIC_API_KEY}"
               --env-vars "ANTHROPIC_API_KEY=secretref:anthropic-key")
fi

echo "==> API app"
az containerapp create --name retail-agent-api --resource-group "$RESOURCE_GROUP" \
  --environment "$ENVIRONMENT" --image "$IMAGE" \
  --registry-server "${ACR_NAME}.azurecr.io" --registry-identity system \
  --target-port 8000 --ingress external \
  --cpu 1.0 --memory 2.0Gi --min-replicas 0 --max-replicas 2 \
  ${SECRET_ARGS[@]+"${SECRET_ARGS[@]}"} --output none

echo "==> Streamlit app"
az containerapp create --name retail-agent-ui --resource-group "$RESOURCE_GROUP" \
  --environment "$ENVIRONMENT" --image "$IMAGE" \
  --registry-server "${ACR_NAME}.azurecr.io" --registry-identity system \
  --command streamlit --args run app.py \
  --env-vars STREAMLIT_SERVER_PORT=8501 STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
  --target-port 8501 --ingress external \
  --cpu 1.0 --memory 2.0Gi --min-replicas 0 --max-replicas 2 \
  --output none

api_url="https://$(az containerapp show -n retail-agent-api -g "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn -o tsv)"
ui_url="https://$(az containerapp show -n retail-agent-ui -g "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn -o tsv)"

echo
echo "API docs:      ${api_url}/docs"
echo "Streamlit app: ${ui_url}"
echo
echo "Apps scale to zero when idle, so the first request after a pause takes ~30s."
echo "Delete everything with: az group delete --name ${RESOURCE_GROUP}"
