# Deployment

## Publishing a model to the deployed app

The Docker image bakes in the release marked `latest` in `src/runitback/nfl/releases.json`.
Merging code doesn't change the deployed model; publishing a release does. Two GitHub Actions
workflows do it end to end. Each publishes a GitHub release with the checkpoint and opens a PR that
updates `releases.json`; **merging that PR** runs the Cloud Run deploy, so a person always approves
what goes live:

- **Train NFL model** (`.github/workflows/train-nfl-model.yml`, run by hand with a version such as
  `v0.2.0`). Downloads and preprocesses every season (raw data is cached between runs), optionally
  trains a held-out model first and stops if its validation loss is above a threshold, then trains on
  all data with lineups and the who head, calibrates and smoke tests it. About 45 minutes on a
  public repository's 4-CPU runner, roughly 1h15 on a private repository's 2-CPU runner.
- **Refresh NFL model data** (`.github/workflows/refresh-nfl-lineups.yml`, Tuesdays 14:41 UTC or by
  hand). Fetches the deployed model, runs `refresh-lineups` and publishes the next patch version
  (`v0.2.0` → `v0.2.1`). Weeks without new games publish nothing. A few minutes.

Repository settings both need: **Settings → Actions → General → Workflow permissions →
"Allow GitHub Actions to create and approve pull requests"**. The workflows request `contents: write`
and `pull-requests: write` themselves. Scheduled and manually started workflows only run from the
default branch, so they start working once this file is on `main`. If an older release PR is still
open when a newer one arrives, close the older one; each PR sets `latest` to its own version.

The same steps by hand:

```bash
runitback nfl train --out runs/nfl/prod --epochs 10 --who --prev-lineup-prob 0.3   # all data, no hold-out
runitback nfl calibrate --ckpt runs/nfl/prod/model.pt --write
sha256sum runs/nfl/prod/model.pt
```

Attach the file to a GitHub release (tag `v0.2.0`, asset `runitback-nfl-model-v0.2.0.pt`), then
`runitback nfl register-release v0.2.0 --ckpt runs/nfl/prod/model.pt --file src/runitback/nfl/releases.json`
adds it with its SHA-256 and makes it the latest. Merging that change to `main` deploys it.

**Weekly refresh, no retraining.** A checkpoint carries pre-game team ratings and, for lineup models,
each team's default depth chart (its most recent game), the player directory (career games, usage
multipliers, recent-usage features) and head-coach records. All of these are frozen when it's built.
`refresh-lineups` downloads the latest nflverse data and rebuilds them. The model's weights,
vocabularies and fitted tables stay as trained, and new players and coaches use its NEW / OTHER tokens.
It takes under a minute:

```bash
runitback nfl refresh-lineups --ckpt runs/nfl/prod/model.pt --out runs/nfl/prod/model-refreshed.pt
```

It prints how current the data is, any teams whose latest game is older (byes), and the new file's
SHA-256. Publish the refreshed file as a new release (e.g. `v0.2.1`) as above; the weekly workflow
does this for you. Retrain when the
season rolls over or player vocabularies go stale: players without an embedding fall back to
NEW / OTHER.

## Deploy to Google Cloud Run

The repository includes a Docker image that builds the web app, installs the CPU version of PyTorch,
and downloads the checksum-verified `v0.1.0` NFL model during the image build. It runs the combined
server (`runitback.server:app`); the NBA page loads `RUNITBACK_NBA_CKPT`
(`/app/runs/nba/prod/model.pt`) and the CFB page `RUNITBACK_CFB_CKPT` (`/app/runs/cfb/prod/model.pt`) if the image contains one. Install and authenticate
the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), then create and edit the deployment
environment file:

```bash
gcloud auth login
cp .env.example .env
# Set GOOGLE_CLOUD_PROJECT in .env to your GCP project ID.
./deploy-cloud-run.sh
```

The deploy helper reads `GOOGLE_CLOUD_PROJECT`, `CLOUD_RUN_REGION`, `CLOUD_RUN_SERVICE`, and
`CLOUD_RUN_ALLOW_UNAUTHENTICATED` from `.env`. It deploys from source using Cloud Build. Authentication
is required by default; set `CLOUD_RUN_ALLOW_UNAUTHENTICATED=true` to make the service public. Enable
Cloud Build for the project before using this helper. It limits the service to one instance because
interactive game sessions are held in process memory; active sessions are lost if Cloud Run restarts
that instance.

## GitHub Actions deployment

`.github/workflows/deploy-cloud-run.yml` builds the Docker image on the GitHub-hosted runner, pushes
it to Artifact Registry, and deploys it to Cloud Run when a commit is pushed to `main` (or when
manually started with `workflow_dispatch`). It uses Workload Identity Federation rather than a
long-lived service-account key. The deployed service remains private, and the workflow limits it to
one instance.

One-time GCP setup:

1. Enable the Cloud Run, Artifact Registry, IAM Credentials, and Security Token Service APIs.
2. Create an Artifact Registry Docker repository in the Cloud Run region.
3. Configure Workload Identity Federation for GitHub Actions, restricted to this repository, and
   allow its principal to impersonate a deployment service account. Grant that service account
   `roles/artifactregistry.writer`, `roles/run.admin`, and `roles/iam.serviceAccountUser` for the
   Cloud Run runtime service account.
4. In the GitHub repository's **Settings → Environments**, create an environment named
   `production`. Under **Deployment branches and tags**, restrict it to `main` (and optionally add
   required reviewers). Add these six **environment secrets** to it:
   `GOOGLE_CLOUD_PROJECT` (project ID), `CLOUD_RUN_REGION` (for example `us-central1`),
   `CLOUD_RUN_SERVICE` (for example `runitback`), `GAR_REPOSITORY` (Artifact Registry repository
   name), `GCP_WORKLOAD_IDENTITY_PROVIDER` (full provider resource name,
   `projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/<POOL>/providers/<PROVIDER>`),
   and `GCP_DEPLOY_SERVICE_ACCOUNT` (deployment service-account email).
   The deploy job runs in the `production` environment, so it reads these secrets from there and is
   subject to the environment's protection rules. Repository-level secrets with the same names are
   overridden by the environment's values, so delete any old repository-level copies. If settings are
   missing, the validation step names each missing secret before authentication or deployment starts.
5. Allow the GitHub principal to impersonate the deployment service account. Because the job uses
   an environment, GitHub's OIDC token subject is `repo:mefortunato/runitback:environment:production`
   (not `...:ref:refs/heads/main`). If the provider maps `attribute.repository=assertion.repository`,
   grant:

   ```bash
   gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
     --role=roles/iam.workloadIdentityUser \
     --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_ID}/attribute.repository/mefortunato/runitback"
   ```

   A missing or mismatched binding makes the authentication step fail with
   `Permission 'iam.serviceAccounts.getAccessToken' denied`. If the provider has an attribute
   condition or binds on `google.subject`, update it to match the environment subject above.
   The deployment service account needs `roles/artifactregistry.writer` on the Artifact Registry
   repository (or its project) to push images. The workflow logs Docker in with the federated
   Google access token; if pushes still fail with an upload permission error, verify that role
   binding and that `GAR_REPOSITORY` and `GOOGLE_CLOUD_PROJECT` identify the intended repository.

The workflow's image tag is the commit SHA, so each deployment uses the exact image built for that
commit. No Cloud Build is used by the GitHub Actions workflow.
