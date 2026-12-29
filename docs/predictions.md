# Predictions data

The predictions pages read static JSON from `/data/...`: `runitback-wager web export` writes it from
a trained wager model and its walk-forward backtest. The server serves `/data` from
`$RUNITBACK_PREDICTIONS`, a directory or a zip of one (else from the web build, e.g. `web/public/data` in development), and the
pages show "not available" for anything missing. Locally:

```bash
pip install -e ".[wager]"
runitback-wager web build --sports '[nfl]' --output_dir webdata     # train + backtest (~1 h on 4 CPUs)
runitback-wager web export --data_dir webdata --output_dir out --refresh true
RUNITBACK_PREDICTIONS=out/data runitback serve
```

In production the data is **one `predictions.zip` in a Cloud Storage bucket mounted read-only into
the Cloud Run service** (`RUNITBACK_PREDICTIONS=/mnt/predictions/predictions.zip`). The server keeps
it in memory, so the bucket's use stays in the free tier (5,000 writes and lists, 50,000 reads and
5 GB a month, in `us-central1`, `us-east1` and `us-west1` only): a refresh is one write, not one per
file, and page views make no bucket requests. It lives outside the image, so it refreshes without a redeploy and
deployments keep needing a merge to `main`:

- **Train predictions** (`.github/workflows/train-predictions.yml`, monthly and by hand) trains the
  NFL, NBA and CFB wager models (the NBA's is `prod_pvc_e4`: player values, no foundation folds; the
  CFB's is `pbp32_qb`: college play-by-play folds, one matrix job per season, kept in the
  `foundation-cfb` release, plus starting-quarterback values), backtests them and publishes the
  `predictions-webdata` release asset (backtest seasons are reused through the
  `predictions-backtest-cache` release while the model is unchanged). CFB lines are ESPN's, one
  request per game, so per-season jobs fetch them into the `cfb-espn-cache` release; a first run
  needs `max_new_seasons` 2 until every CFB season is backtested. A failed college job leaves CFB
  out of that run's build (its published data stays) instead of stopping the NFL and NBA. The
  release steps are `scripts/ci/release.sh` (`fetch_folds <sport>`, `fetch_asset`), which fail on a
  `gh` error rather than treating it as "not published yet", and download into `dl/<sport>/` so two
  sports' same-named files never meet.
- **Refresh predictions** (`.github/workflows/refresh-predictions.yml`, daily and before each NFL
  kickoff window; NBA lines only on the daily run and manual runs, to spare the Odds API quota; CFB
  lines are ESPN's, no key or quota, on every run) downloads that release, re-downloads results and lines (The Odds API with the
  `ODDS_API_KEY` secret; without it the previous lines carry over), refreshes team state (no
  retraining), exports, and replaces `predictions.zip` in the bucket. Each sport exports in its own job at the
  same time (`web export --sports`), and a `publish` job combines them (`web merge`); a sport whose
  job fails keeps its published files while the others update. The pages pick them up within about
  10 minutes: the server looks for a new archive every 5 minutes, the mount caches metadata for 5, and `/data` responses carry `Cache-Control: no-cache`.
  The NHL, NBA, WNBA and Premier League jobs keep finished seasons' files and finished games' lines
  in the Actions cache between runs, so a run requests only the current season's files and the newest
  games' lines. The cache starts over each week (to pick up a source's corrections) and when the code
  that parses it changes.
- **Deploy to Cloud Run** mounts the bucket when the `PREDICTIONS_BUCKET` secret is set (it also
  switches the service to the second-generation execution environment, which Cloud Storage volumes
  need). Without the secret the app deploys as before and the predictions pages are empty.

The NFL wager model reads the play-by-play generator's frozen game embeddings in its history tokens
(the `pbp32` arm of [the foundation experiment](../experiments/nfl/README.md): at least as good as the
box-score model on every market). It needs one foundation model per test season, so the backtest
of each season and the model for upcoming games only use a play-by-play model that never trained on
the games they predict. `runitback nfl foundation` keeps them in `foundation/nfl/fold<season>/`. It
trains a missing fold (about an hour; once per season) and adds newly played games to the
embedding tables. The wager side uses them when `RUNITBACK_NFL_FOUNDATION` names that directory;
without it, the model is the box-score one. Both workflows set it, and the folds live in the
`foundation-nfl` release. Locally:

```bash
runitback nfl foundation                    # trains folds missing from foundation/nfl
RUNITBACK_NFL_FOUNDATION=foundation/nfl runitback-wager web build --sports '[nfl]' --output_dir webdata
```

It also reads **player values** (the `pbp32_pvc` arm of [the personnel
experiments](../experiments/nfl/README.md#player-values-who-plays-straight-into-the-wager-model), 4
seeds): a weekly, leak-free adjusted plus-minus for every player, summed over each team's projected
lineup (published depth chart minus players ruled out) per position group. The model sees only each
group's change against the team's last 8 lineups, through sign-constrained additive terms on the
margin and total, so a better player at any position always moves the prediction his team's way.
`runitback nfl player-values` (~5 minutes) writes them to `player_values/nfl/`: `pv.parquet` for
the model, `lineups.parquet` and `slots.json` for the **lineup editor** on each upcoming game's
page. Because the lineup terms are additive, the page re-prices an edited lineup exactly as the
model would (`web/src/predictions/lib/lineups.ts`). The wager side uses them when
`RUNITBACK_NFL_PLAYER_VALUES` names that directory (and the foundation is on). Both workflows
rebuild them: Refresh predictions picks up the latest depth charts and injury reports each run.

```bash
runitback nfl player-values                 # player_values/nfl
RUNITBACK_NFL_FOUNDATION=foundation/nfl RUNITBACK_NFL_PLAYER_VALUES=player_values/nfl \
  runitback-wager web build --sports '[nfl]' --output_dir webdata
```

`runitback-wager web export --player_values '{nfl: player_values/nfl}'` also writes `nfl/players.json`
for the **Players** tab (this season's players ranked by value within each position group; it reads
`data/nfl/processed` too, `--data_root` moves it). Refresh predictions passes it.

Run the build and export from the directory that holds `foundation/nfl` and `player_values/nfl`:
the trained model stores both tables' paths relative to it.

The bucket must be in a single region with a free tier (`us-central1`, `us-east1` or `us-west1`, the
service's if it is one of them): a multi-region bucket (`US`, the default without `--location`) is
billed from the first write. Soft delete is off because a refresh regenerates everything.

One-time setup (the deploy service account is the one the deploy workflow already uses; the Cloud
Run runtime service account is the service's, by default the Compute Engine default account):

```bash
gcloud storage buckets create "gs://${PREDICTIONS_BUCKET}" --project "$GOOGLE_CLOUD_PROJECT" \
  --location us-central1 --uniform-bucket-level-access --soft-delete-duration=0
# Refresh predictions writes the files
gcloud storage buckets add-iam-policy-binding "gs://${PREDICTIONS_BUCKET}" \
  --member "serviceAccount:${GCP_DEPLOY_SERVICE_ACCOUNT}" --role roles/storage.objectAdmin
# the running service reads them
gcloud storage buckets add-iam-policy-binding "gs://${PREDICTIONS_BUCKET}" \
  --member "serviceAccount:${CLOUD_RUN_RUNTIME_SERVICE_ACCOUNT}" --role roles/storage.objectViewer
```

Then add `PREDICTIONS_BUCKET` (the bucket name, without `gs://`) and optionally `ODDS_API_KEY`
to the `production` environment's secrets, run **Train predictions** once (it starts the first
refresh), and redeploy (or push to `main`) so the service mounts the bucket. If the `production`
environment requires a reviewer, scheduled refreshes wait for one; give the refresh workflow an
environment without that rule holding the same Google Cloud secrets. `deploy-cloud-run.sh` reads
`PREDICTIONS_BUCKET` from `.env` the same way.
