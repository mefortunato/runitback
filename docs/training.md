# Training and using the simulators

```bash
pip install -e ".[data,dev]"   # adds sportsdataverse and test tools
```

## Pipeline

```bash
runitback nfl download --start 1999 --end 2026     # raw parquet → data/nfl/raw/ (+ players/: snaps, participation, coaches)
runitback nfl preprocess --start 1999 --end 2026   # → data/nfl/processed/{games,plays,ratings}.parquet, prints engine agreement
                                                   #   + {player_games,personnel,coaches,coach_games,players}.parquet
# held-out evaluation run (validation = 2025 week 10+ and playoffs)
runitback nfl train --out runs/nfl/eval --val-season 2025 --epochs 10
runitback nfl evaluate --ckpt runs/nfl/eval/model.pt --sims 200
runitback nfl calibrate --ckpt runs/nfl/eval/model.pt --season 2024   # grid-search strength_scale by Brier
# production model on all data
runitback nfl train --out runs/nfl/prod --epochs 10
```

Training uses lineups whenever the processed player tables exist; `--no-lineups` trains the
team-only model. `evaluate` scores a lineup model three ways: with who actually played,
with each team's previous-game lineup (what the app defaults to), and with no depth charts.

The default model (d_model 192, 4 layers, 2.6M params) trains on a 4-core CPU in about 40
minutes.

**GPU training.** `train` (NFL and NBA) picks a device with `--device auto` (the default): a CUDA
GPU if PyTorch sees one, then Apple Silicon (MPS), then the CPU. Pass `--device cpu`, `cuda`,
`cuda:1` or `mps` to choose. On CUDA GPUs with bfloat16 support (Ampere and newer) training uses
bf16 mixed precision and TF32 matmuls; turn mixed precision off with `--no-amp`. Install a
CUDA build of PyTorch first (see [pytorch.org](https://pytorch.org/get-started/locally/)). A GPU
makes larger models practical, e.g.:

```bash
runitback nfl train --out runs/nfl/prod --epochs 10 --d-model 384 --n-layers 8 --n-heads 8 --batch-size 128
```

Checkpoints are always saved with CPU weights, so a model trained on a GPU loads and serves the
same way on a CPU-only machine.

## Use it

**Web app**

```bash
runitback serve --nfl-ckpt runs/nfl/prod/model.pt --nba-ckpt runs/nba/prod/model.pt   # http://127.0.0.1:8000 (serves web/dist)
# frontend dev: (cd web && npm run dev)    # Vite on :5173, proxies /api to :8000
```
In the **Season** view, pick a season (2002–2040, the 32-team era) and run. The backend builds the
schedule from the NFL formula: home-and-away division games; one same-conference division and one
other-conference division in full, on the league's three- and four-year rotations; the same-place
finishers of the other two same-conference divisions; and, from 2021, a 17th game against the
same-place finisher of the other-conference division the team plays in full two seasons later
(hosted by the AFC in odd years). Finish positions come from the previous season's results, read
from `data/nfl/processed` or the raw play-by-play, but only when that season is complete; otherwise
checkpoint preseason Elo stands in, and the UI says which source was used. Each team gets one bye in
the midseason window and the final week is all division games. Standings use the NFL tiebreakers
(head-to-head, division, common games, conference, strength of victory/schedule, net points, coin
toss). The app then runs the era's 12- or 14-team playoffs and saves trainer-format Parquet files
under `data/nfl/synthetic/<season>/<job-id>` (set `RUNITBACK_NFL_DATA` to move `data/nfl`).

Team strengths are each team's preseason rating, held fixed for the season (*checkpoint*), shuffled
between teams (*randomized*) or league average (*neutral*). The exported `ratings.parquet` holds
these unscaled ratings with the same columns as the processed data.

To fine-tune on simulated seasons, combine them with the real data and start from a checkpoint
(`--data` can be repeated). Synthetic seasons train the model but are kept out of the checkpoint's
pre-game rating lookups. Fine-tuning does not carry over `strength_scale`, so re-run `calibrate`:

```bash
runitback nfl train --init runs/nfl/prod/model.pt --data data/nfl/processed \
  --data data/nfl/synthetic/2027/<job-id> --out runs/nfl/finetune --epochs 2 --lr 2e-4
```

**Python**

```python
from runitback.nfl import Simulator, simulate_games
sim = Simulator.load("runs/nfl/prod/model.pt")
r = simulate_games(sim, home="KC", away="BUF", season=2026, n=1000, seed=0)
print(r.home_win, r.home_score_mean, r.away_score_mean, r.margin_quantiles)
r.scores   # [(home, away), ...] for every simulated game

# lineup what-ifs (lineup models): groups you pass replace the team's most recent game
sim.lineup_spec("KC", "BUF")["home"]["depth_chart"]["QB"]      # ['00-0033873'] (Patrick Mahomes)
r = simulate_games(sim, home="KC", away="BUF", season=2026, n=1000, seed=0,
                   lineups={"KC": {"depth_chart": {"QB": ["NEW"]}, "coach": "Andy Reid"}})
```

To continue a game in progress, call `sim.rollout(state, n, history=[(state, outcome), ...])`.

**HTTP**

```bash
curl -X POST localhost:8000/api/nfl/simulate -H 'Content-Type: application/json' \
  -d '{"home":"KC","away":"BUF","season":2026,"n":1000}'
```

`/simulate` and `POST /games` take `"lineups": {"KC": {"coach": "...", "depth_chart": {"QB": [ids or "NEW"], ...},
"snap_shares": {"<player id>": 0.8}}}` (lineup models; `snap_shares` optional). `GET /teams/{team}/lineup` returns
the default depth chart with player details and coach record, plus the team's players to pick from;
`GET /players?q=&group=` searches the league; `GET /coaches` lists coaches. In the web app, **Depth charts &
coaches** opens the editor for both teams.

Interactive endpoints (all under `/api/nfl`): `POST /games`, `POST /games/{id}/step {play_type?, count?, temperature?}`,
`POST /games/{id}/undo`, `GET /games/{id}`, `GET /games/{id}/winprob?n=200`, `GET /teams`,
`POST /seasons`, `GET /seasons/{id}`. The same NFL routes are still served without the `/nfl`
prefix (`/api/simulate`, ...) for clients written before the NBA was added.


Interactive next-play inference takes priority over win-probability and forecast rollouts, which
yield between model calls so background simulations do not hold up the game.

**CLI**

```bash
runitback nfl simulate KC BUF --season 2026 --n 1000 --out results.json   # or .csv (one row per game)
```

## The weekly fit cache

Player values are one ridge fit a week, and past weeks do not change unless their inputs do. With
`RUNITBACK_FIT_CACHE=<dir>`, `runitback.core.fit_cache` keeps each fit and reuses it only when the fit
settings, the fitter and sport source files, and every event and player position in its window all match.

Train predictions publishes the fits as `fits-<sport>.tar.gz` in the `player-value-fits` release; Refresh
predictions and the experiment workflows download them (`use_fit_cache` in `scripts/ci/release.sh`). The
men's college basketball experiment publishes its own, since Train does not build those values. The
refresh sets `RUNITBACK_FIT_CACHE_STALE=1` for the NHL only: a full refit is longer than its job, so a week
whose data was corrected keeps its cached fit, with a warning, until Train refits it.

A change to `core/player_values.py` or to a sport's `player_values.py` invalidates that sport's entries.
For the NHL, run Train predictions after merging such a change: until then the refresh cannot refit every
week in time and keeps the published NHL files.
