# WNBA

The WNBA is another `League` value of the basketball engine (`WNBA` in `src/runitback/nba/league.py`; W1,
`docs/multisport/PLAN.md`). It keeps the NBA's events and rules and adds what the WNBA does differently, as
the play-by-play shows it (`experiments/wnba/README.md`):

- **Periods and clock.** Four 10-minute quarters and 5-minute overtimes, a 24-second shot clock. Jump balls start
  the game and each overtime; as in the NBA, the team that loses the opening tip starts the 2nd and 3rd quarters.
- **Team fouls and the bonus.** Fouls are events, as in college (`fts_0` is a foul with no free throws). The 5th
  team foul of a quarter and the 4th of an overtime are two shots; counts reset every period; inside a period's
  last two minutes a team's 2nd foul is two shots too (the engine raises a late foul's count to one below the
  limit, so no extra state is needed). Offensive fouls and technicals are not team fouls. Flagrant, clear-path,
  take and away-from-play fouls give the shots *and* the ball.
- **Timeouts.** The rules changed (full and 20-second timeouts to 2023, full ones from 2024); the engine allows 7
  a game, 5 in the 4th quarter and 2 more per overtime, which keeps all but 10 of the 39,264 real timeouts.
- **18 franchises**, keyed by ESPN team id as the franchise's latest abbreviation (Detroit, Tulsa and Dallas are
  `DAL`; San Antonio and Las Vegas `LV`), as `runitback.wager.wnba` keys them. All-Star teams are dropped.

```bash
runitback wnba download --start 2006           # → data/wnba/raw/pbp_<season>.parquet (seasons are calendar years)
runitback wnba preprocess --start 2006 --jobs 4  # → data/wnba/processed/{games,plays,ratings}.parquet, replay.json
runitback wnba foundation --season 2026        # → foundation/wnba/fold2026/{model.pt,pca_32.npz,pbp_32.parquet}
```

**Engine replay check:** replaying every real 2006–2026 event through the engine reproduces the next real state
(period, phase, possession, free throws left, score, team fouls) on **99.50%** of 1.20M transitions; 4,954 of the
4,972 franchise games pass the 90% bar. `.github/workflows/wnba-foundation.yml` rebuilds the data and trains one
fold per test season (2022–2027) in matrix jobs, each on every season before it.

**Player values and projected lineups (W2).** The NBA's pipelines (N1–N3) with the WNBA's settings: on-court fives
from the box-score starters and substitutions (both sides have five on court for 99.87% of 1.93M events,
2006–2026), the box-score roster minus injury did-not-play reasons as the projected rotation (200 team minutes),
and weekly possession-level adjusted plus-minus (`runitback.nba.player_values.WNBA_VALUES`: ridge penalty 2,000,
75 minutes for a player's own coefficient, tuned on 2017–2021). Teams are keyed as `runitback.wager.wnba` keys
them, so `pv.parquet` joins the wager model's rows directly. The wager experiments (`experiments/wnba/wager.yaml`,
`.github/workflows/wnba-wager-experiment.yml`) are written up in `experiments/wnba/README.md`.

```bash
runitback wnba players --start 2006            # downloads the player box scores; → on_court, player_games, players
runitback wnba lineups                         # → data/wnba/processed/projected_lineups.parquet
runitback wnba player-values --lineups data/wnba/processed/projected_lineups.parquet   # → player_values/wnba/pv.parquet
```
