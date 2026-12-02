# MLB

`runitback.mlb` holds MLB's plate-appearance data, the input to the MLB player model
(`docs/multisport/PLAN.md`, packages M1-M5). There is no MLB simulator yet; the MLB wager model
(box score baseline) is `runitback.wager.mlb`.

```bash
runitback mlb download --start 2014 --end 2026   # finished games' live feeds → data/mlb/raw/feeds/<season>/<pk>.json.gz
runitback mlb process --start 2014 --end 2026    # → data/mlb/processed/{pa,games,lineups,substitutions,players,re}_<season>.parquet
runitback mlb probables 2026-07-04               # announced probable pitchers and posted lineups, as listed now
```

- **Source.** MLB's Stats API: the season schedule, then each game's live feed
  (`api/v1.1/game/{pk}/feed/live`). Requests are spaced 0.1 s apart across 4 threads, with
  backoff on 429 / 5xx; a season is about 2,500 requests and 4.5 minutes. Finished games are
  cached (pruned, about 30 KB each, 76 MB a season) and never requested again.
- **`pa_<S>`**: one row per plate appearance: batter, pitcher, handedness, lineup spot, the
  base / out state at the start, just before the result (after steals, wild pitches, pickoffs)
  and at the end, the result (`1B` .. `HR`, `BB`, `K`, `OUT`, ...), runs, the score, the
  defense's `fielder_2` .. `fielder_9`, and RE24 run values. The state is replayed from the runner
  movements, with the automatic runner on second in regular-season extra innings from 2020, and
  checked against the feed (`checks_<S>.json`). On 2023-2024 (4,943 games, 373,774 plays) there
  were 3 runner-start, 4 end-of-play bases, 1 runs and 11 fielding-credit (of 413,317)
  disagreements, and every game's PA count equals its box score's.
- **Run values** use run expectancy fit on the season before (`re_<S>`), so season S never sees
  itself; the first season processed gets NaN, so start one season early.
- **`games_<S>`** has the feed's probable and the actual starting pitchers. For finished games the
  Stats API reports the starter as the probable (they agree in 99.8% of 2024 games), so it is
  not a record of who was announced. `lineups_<S>` and `substitutions_<S>` are who played and
  every change in order.

## MLB projected lineups

```bash
runitback mlb lineups                       # → data/mlb/processed/{projected,posted}_lineups.parquet, prints the check
runitback mlb lineups --sp rotation         # leak-free starter: the team's starter 5 team-games ago
runitback mlb lineups --live 2027-04-01     # also upcoming games → projected_lineups_upcoming.parquet
```

`src/runitback/mlb/data/lineups.py` (work package M3) projects each team-game's starting pitcher
and batting order from what is known before first pitch. One row per (game, side, role, spot):
the SP and nine batters, with fielding position, handedness, the opposing starter and his hand,
the DH rule, `source` and the game the lineup was copied from.

- **Starting pitcher:** the feed's probable, as the sportsml loader uses. **Leak:** for finished
  games the Stats API's probable is the actual starter (99.8% agree), so a late scratch counts as
  known. `--sp rotation` is the leak-free alternative.
- **Batting order:** the team's most recent starting lineup against a starter of the same hand as
  this game's opposing (projected) starter, under the same DH rule (`prev_hand`), falling back to
  the latest lineup (`prev`) and then earlier seasons. Batters who have since appeared for another
  team are replaced by the team's latest starter at that position (`filled`); with no DH the
  pitcher's spot gets this game's starter. The DH rule is known in advance: universal in 2020 and
  from 2022, American League parks only before.
- **Posted lineup:** teams post lineups a few hours before first pitch, but the Stats API keeps no
  history of them, so `posted_lineups.parquet` uses the actual starting nine (leak: a scratch
  after posting counts as known). For upcoming games the posted lineup is used once a team has
  posted nine, else the projection.

Check against what happened, 2018-2025 (`runitback mlb lineups`; team-games with a previous
game; "previous game" is the naive baseline of the team's last lineup as played):

| Season | Team-games | Probable SP started | Rotation SP started | Batters right (prev. game) | Right spot (prev. game) | Lineup from same hand |
|---|---|---|---|---|---|---|
| 2018 | 4,898 | 99.9% | 77.2% | 78.7% (74.8%) | 54.4% (49.6%) | 98.1% |
| 2019 | 4,932 | 99.7% | 78.3% | 77.9% (74.7%) | 54.0% (49.6%) | 97.6% |
| 2020 | 1,902 | 99.6% | 64.9% | 78.5% (74.4%) | 52.3% (47.4%) | 96.8% |
| 2021 | 4,932 | 99.8% | 68.9% | 78.2% (74.8%) | 52.1% (47.6%) | 97.6% |
| 2022 | 4,940 | 99.7% | 69.4% | 78.4% (74.2%) | 50.9% (46.2%) | 98.8% |
| 2023 | 4,942 | 99.9% | 74.1% | 79.6% (74.4%) | 53.3% (46.9%) | 98.8% |
| 2024 | 4,944 | 99.9% | 76.1% | 80.7% (75.6%) | 55.0% (48.6%) | 98.8% |
| 2025 | 4,954 | 99.8% | 76.6% | 80.9% (76.1%) | 54.9% (47.9%) | 98.8% |

The same-hand lookup beats the previous game every season, by 3.1-5.1 points of starting batters.
The DH rule matches the lineups of all 18,237 games. Dropping batters who had not batted in the
team's last 3-8 games (likely injured) moved the hit rate by -0.1 to +0.3 points, so it was left
out. The probable SP's ~99.8% is the leak described above, not a forecast; the rotation rule (65-78%)
is what a leak-free starter guess gets.
