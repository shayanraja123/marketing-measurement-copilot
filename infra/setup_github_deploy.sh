#!/usr/bin/env bash
# One-time setup so GitHub Actions can deploy the API to Cloud Run, with no key stored anywhere.
#
#   1. A service account for GitHub to act as, with only the roles a source deploy needs
#   2. Workload Identity Federation: Google trusts GitHub's short-lived tokens, but only from this
#      repository's main branch
#   3. A cleanup rule that keeps the 3 newest images, so storage stays inside the free tier
#
# Run from the project folder:  bash infra/setup_github_deploy.sh
# Safe to run again: steps that already exist are skipped.
set -euo pipefail

PROJECT_ID=marketing-measurement-515620
REGION=us-central1
REPO=shayanraja123/marketing-measurement-copilot
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
DEPLOYER="github-deployer@${PROJECT_ID}.iam.gserviceaccount.com"
BUILD_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"   # builds the image and runs the service

echo "==> Enabling the APIs federation needs"
gcloud services enable iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com --project "$PROJECT_ID"

echo "==> 1. Deployer service account"
if ! gcloud iam service-accounts describe "$DEPLOYER" --project "$PROJECT_ID" >/dev/null 2>&1; then
  gcloud iam service-accounts create github-deployer --project "$PROJECT_ID" \
    --display-name "GitHub Actions deployer"
  sleep 15   # new accounts take a moment to become usable
fi
for ROLE in roles/run.sourceDeveloper roles/serviceusage.serviceUsageConsumer; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$DEPLOYER" \
    --role "$ROLE" --condition=None --quiet >/dev/null
done
# Deploying from source runs the build and the service as BUILD_SA, so the deployer may act as it
gcloud iam service-accounts add-iam-policy-binding "$BUILD_SA" --project "$PROJECT_ID" \
  --member "serviceAccount:$DEPLOYER" --role roles/iam.serviceAccountUser --quiet >/dev/null

echo "==> 2. Workload Identity Federation"
if ! gcloud iam workload-identity-pools describe github --location global --project "$PROJECT_ID" >/dev/null 2>&1; then
  gcloud iam workload-identity-pools create github --location global --project "$PROJECT_ID" \
    --display-name "GitHub Actions"
fi
if ! gcloud iam workload-identity-pools providers describe github-repo --location global \
    --workload-identity-pool github --project "$PROJECT_ID" >/dev/null 2>&1; then
  gcloud iam workload-identity-pools providers create-oidc github-repo --location global \
    --workload-identity-pool github --project "$PROJECT_ID" --display-name "This repo, main branch" \
    --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition "assertion.repository == '${REPO}' && assertion.ref == 'refs/heads/main'"
fi
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER" --project "$PROJECT_ID" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/github/attribute.repository/${REPO}" \
  --quiet >/dev/null

echo "==> 3. Image cleanup rule"
gcloud artifacts repositories set-cleanup-policies cloud-run-source-deploy --project "$PROJECT_ID" \
  --location "$REGION" --policy infra/artifact-cleanup-policy.json --no-dry-run --quiet >/dev/null

echo
echo "Done. The workflow (.github/workflows/ci.yml) uses:"
echo "  workload_identity_provider: projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/github/providers/github-repo"
echo "  service_account:            ${DEPLOYER}"
