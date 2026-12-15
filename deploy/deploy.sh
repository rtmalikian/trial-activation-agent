#!/usr/bin/env bash
# One-command GCP deployment: Artifact Registry + Cloud Run + BigQuery sink.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"

gcloud services enable run.googleapis.com aiplatform.googleapis.com \
  bigquery.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com --project "$PROJECT_ID"

gcloud artifacts repositories create trial-activation \
  --repository-format=docker --location="$REGION" \
  --project "$PROJECT_ID" || true

gcloud builds submit --config cloudbuild.yaml \
  --substitutions=_REGION="$REGION" --project "$PROJECT_ID"

bq query --use_legacy_sql=false --project_id="$PROJECT_ID" \
  < deploy/bigquery_traces.sql

echo "Deployed. Traces land in Langfuse (when keys are set) and BigQuery agent_observability.traces."
