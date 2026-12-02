# College football

`runitback.cfb` holds college football's play-by-play and player data, the NFL engine adapted to
college rules with its generator (the college `pbp32` foundation folds), and quarterback values: the
inputs to the CFB player model (`docs/multisport/PLAN.md`, packages F1-F3). The CFB wager model
(box-score baseline) is `runitback.wager.cfb`.

## Engine and generator (F1)

The NFL engine with college rules, and the NFL play transformer trained on college plays. There is
no college personnel data, so the model is team-level (team-season tokens and pre-game EPA/Elo
ratings, no lineups). Results: `experiments/cfb/README.md`, "Foundation folds".

```bash
runitback cfb download --start 2004 --end 2026     # → data/cfb/raw/{pbp,player_box,schedule}_<season>.parquet
runitback cfb preprocess --start 2004 --end 2026   # → data/cfb/processed/{games,plays,ratings}.parquet, replay.json
runitback cfb foundation --season 2025             # → foundation/cfb/fold2025/{model.pt,pca_32.npz,pbp_32.parquet}
```

| Piece | File | What it does |
|---|---|---|
| Rules engine | `src/runitback/cfb/engine/rules.py` | the NFL engine with tries from the 3, untimed overtime from the opponent's 25 (two-point tries required from the 3rd period, 2nd from 2021; two-point shootout from the 5th period in 2019-20, the 3rd from 2021), walk-off and defensive-score endings, one timeout per overtime period, no ties |
| Preprocess | `src/runitback/cfb/data/preprocess.py` | ESPN rows → (state, outcome) sequences in the NFL schema: tries split out of touchdown rows, kickoffs under the kicking team, penalties folded into plays recovered from the next down, dropped pre-snap fouls and repeated plays repaired, coarse clocks interpolated and flagged (`elapsed_known`: no elapsed loss) |
| Folds | `src/runitback/cfb/foundation.py` | `CFBGenerator`, the S3 fold generator; `.github/workflows/cfb-foundation.yml` trains one fold per test season in a matrix job, rebuilding the data from the release |

**Replay check (2004-2026, 18,281 games).** Applying each real outcome to the real state reproduces the
next state on 98.1% of regulation transitions, and on 98.7% in the 16,659 games kept (a game is kept
when 95% of its transitions agree): 98.9-99.4% from 2014 on, 97.1-98.4% for 2004-2013. The engine
reaches the real final score in 99.2% of games. The misses are in the feed rather than the rules:
plays missing from it (a down skipped, a touchdown row absent), wrong down or distance fields, and
games listed out of order. Overtime rows are often incomplete (88.8% of overtime transitions agree),
so a game keeps its overtime only when all of it replays (329 games); the overtime rules are covered
by unit tests (`tests/cfb/test_engine.py`). About half the games (9,293) have a per-play clock; the
rest only update it every few plays.

## College football generator

`runitback.cfb.sim` is the NFL sampler under the college rules engine (`runitback.cfb.engine.rules`:
tries from the 3, untimed overtime from the 25); the model is the team-level NFL play transformer
trained on college plays, so there are no lineups, player stats or season simulator. Teams are ESPN
team ids; `GET /api/cfb/teams` lists `{id, name}` and every other route speaks school names. Routes
as the NFL's: `POST /api/cfb/simulate`, `POST /api/cfb/games`, `.../step`, `.../undo`, `.../winprob`.

Train locally with `runitback cfb download --no-players`, `runitback cfb preprocess` and
`runitback cfb train` (adds the school names to `runs/cfb/prod/model.pt`), or publish a model with
the **CFB model** workflow (started by hand: trains on every season, releases it as `cfb-<version>`
and opens the PR that registers it in `src/runitback/cfb/releases.json`; merging that PR deploys it).
`runitback cfb fetch-model` downloads the registered one; `RUNITBACK_CFB_CKPT` moves the default.

## Players and quarterback values (F2)

```bash
runitback cfb download --start 2012 --end 2026        # → data/cfb/raw/{pbp,player_box,schedule}_<season>.parquet (SportsDataverse)
runitback cfb players --start 2012 --end 2026         # → data/cfb/processed/{qb_plays,team_games,players}.parquet, prints id coverage
runitback cfb player-values --start 2012 --end 2026   # → player_values/cfb/{pv.parquet,starters.parquet,usage.json,values_latest.csv}
```

- **Ids.** College play-by-play has no on-field personnel, only the passer / rusher / receiver.
  ESPN athlete ids come with the play-by-play for over 99.6% of passes from 2014; the rest are
  matched by name to the player box scores (`runitback.cfb.data.players`).
- **Quarterback values** (`runitback.cfb.player_values`). EPA per quarterback play (dropbacks and
  quarterback runs) on the `runitback.core` ridge fitter, with situation, FCS-defense and defense
  team-season controls; refit weekly on earlier plays only, in points per game over replacement.
- **`pv.parquet`** gives each wager team-game its projected starter's value (the previous game's
  starter) and the starting-QB-change term (vs the team's last 7 starters), in the layout of
  `runitback.wager.cfb.lineup.LINEUP`. Write-up: `experiments/cfb/README.md`.
