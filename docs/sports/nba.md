# NBA

Generates NBA games one **event** at a time with the same design: a causal transformer samples
what the team with the ball does next, and a deterministic rules engine applies it.

- **Web app** (`/nba`): step an event or a whole possession at a time, simulate to the end of the
  quarter or game, call 2s, 3s and timeouts, auto-play, undo, and follow the scoreboard, shot
  chart, line score, team stats and live win probability. Forecast a matchup over 1,000 games, or
  simulate a full season: 82-game schedule, play-in and best-of-seven playoffs.
- **External use**: Python API, HTTP endpoints under `/api/nba`, and the CLI.

Data comes from [SportsDataverse](https://www.sportsdataverse.org/) (`sportsdataverse.nba.load_nba_pbp`,
ESPN play-by-play published by hoopR), 2002–present. Seasons are named by the year they end in
(2026 = 2025-26), as in the data. Team abbreviations are the NBA's (`GSW`, `NYK`, `SAS`, ...);
ESPN and historical ones (`GS`, `NJ`, `SEA`, ...) are mapped to the current franchise.

| Piece | File | Notes |
|---|---|---|
| Vocabularies | `src/runitback/nba/vocab.py` | event types, results, phases, teams |
| Rules engine | `src/runitback/nba/engine/rules.py` | `apply_outcome(state, outcome)`, legality, quarters, OT |
| Preprocessing | `src/runitback/nba/data/preprocess.py` | ESPN rows → (state, event); results derived from what happens next |
| Ratings | `src/runitback/nba/data/ratings.py` | efficiency vs league average (EWMA) and Elo |
| Players | `src/runitback/nba/data/players.py` | on-court fives for every event (box-score starters + substitutions, period starts inferred, missing subs repaired); per-game player table (minutes, starter, DNP reason) and player directory |
| Player values | `src/runitback/nba/player_values.py` | possessions from the play-by-play; weekly, leak-free possession-level adjusted plus-minus (offense and defense, G / F / C replacement levels) on the `runitback.core` fitter; each team-game's `pv.parquet` row (`experiments/nba/README.md`) |
| Model | `src/runitback/nba/model/transformer.py` | core trunk; heads type → result → clock |
| Sampler / API / routes | `src/runitback/nba/sim/`, `src/runitback/nba/server/app.py` | `simulate_games`, FastAPI |
| Season simulator | `src/runitback/nba/sim/season.py` | schedule formula, standings and tiebreakers, play-in, playoffs |
| Web | `web/src/nba/` | page, court/shot chart, box score |

**Events** (`play_type` → `result` → `elapsed` seconds):
`jump_ball` (won/lost) · `shot2`, `shot3` (made, made_fouled = and-one, missed_off, missed_def,
missed_fouled) · `free_throw` (made, missed, or on the last of a trip missed_off/missed_def) ·
`turnover` · `foul` (non-shooting foul that sends the offense to the line for 1–3 free throws) ·
`technical` (a technical free throw made by either team, or missed) · `timeout` (offense/defense) ·
`run_out` (the team holds the ball until the period ends). Rebounds are folded into the miss they
follow, so possession always follows from the outcome. Side-out fouls, substitutions and
violations that don't change possession are not events; their clock time goes to the next event.

**Engine rules**: 12-minute quarters and 5-minute overtimes; the team that loses the opening tip
starts the 2nd and 3rd quarters and the winner the 4th; every overtime starts with a jump ball;
free throws awarded at the buzzer are shot before the period ends; 7 timeouts per game, at most
4 in the 4th quarter, 2 per overtime; no ties.

**Engine replay check:** replaying every real 2021–2027 event through the engine reproduces the
next real state (period, phase, possession, free throws left, score) on **99.48%** of 2.2M
transitions, and every kept game ends at its real final score.

**Per-event input features:** period, clock, phase, free throws left, score difference, timeouts,
home/away, offense and defense team and team-season embeddings, season, regular season vs.
playoffs, the previous event, and five **team-strength ratings** from the offense's point of
view: its offensive and defensive efficiency, the opponent's, and the Elo difference. Efficiency
is points per 100 possessions relative to the league average so far that season, as an
exponentially weighted average (α=0.08); Elo is 538-style (K=20, home advantage 100,
margin-of-victory multiplier). Both regress a quarter of the way to the mean between seasons.

## Evaluation (smoke run)

A small model (d_model 128, 3 layers, 0.8M params, 3 epochs, about 12 minutes on a 4-core CPU)
trained on 2020-21 to the first 60% of 2025-26, evaluated on 150 games from the rest of 2025-26
with 100 simulations each:

| | Model | Elo alone | Spread |
|---|---|---|---|
| Brier (coin flip 0.25) | 0.216 | 0.200 | 0.186 |
| Picked winner | 66% | 73% | 69% |
| Margin error (pts) | 13.2 | – | 12.3 |

Simulated games match real ones closely (per game, both teams, simulated vs. real): 283 vs 286
events, 108 vs 107 two-point attempts, 69 vs 69 three-point attempts (26 vs 26 made), 43 vs 45
free throws, 27 vs 28 turnovers, 30 vs 30 offensive rebounds, 225 vs 228 total points. Predicted
margins correlate 0.77 with the spread. As with the NFL, the win-probability gap to Elo and the
spread is mostly about information the model doesn't have (rosters, injuries, rest); a bigger
model, more seasons and `calibrate` are the obvious next steps.

## NBA pipeline

```bash
pip install -e ".[data,dev]"
runitback nba download --start 2015 --end 2027      # raw parquet (play-by-play + player box) → data/nba/raw/
runitback nba players --start 2015 --end 2027       # → data/nba/processed/{on_court,player_games,players}.parquet, prints the 5-on-court check
runitback nba lineups [--live]                      # → data/nba/processed/projected_lineups.parquet (+ _upcoming with --live), prints the check vs actual
runitback nba player-values --start 2015 --end 2027 # → data/nba/processed/possessions.parquet; player_values/nba/{pv.parquet,slots.json,values_latest.csv}
runitback nba player-values --lineups data/nba/processed/projected_lineups.parquet \
    --upcoming data/nba/processed/projected_lineups_upcoming.parquet   # + upcoming games' pv rows and the game pages' lineup editor (lineups.parquet); RUNITBACK_NBA_PLAYER_VALUES=player_values/nba turns the lineup terms on
runitback nba preprocess --start 2015 --end 2027    # → data/nba/processed/{games,plays,ratings}.parquet, prints engine agreement
runitback nba train --out runs/nba/eval --val-season 2026        # hold out the last 40% of 2025-26
runitback nba evaluate --ckpt runs/nba/eval/model.pt
runitback nba calibrate --ckpt runs/nba/eval/model.pt --season 2025   # strength_scale by Brier
runitback nba train --out runs/nba/prod                           # production model on all data
runitback nba foundation --root foundation/nba                  # pbp32 folds (one generator per test season) for the wager model
runitback serve                                                   # http://127.0.0.1:8000/nba
runitback nba simulate BOS NYK --season 2027 --n 1000
runitback nba season --season 2027 --seed 0 --out season.json   # full season + playoffs
```

**Projected lineups** (`runitback nba lineups`, `runitback.nba.data.lineups`). Each team-game's
expected players, minutes and starters from what is known at tip-off. NBA injury reports have no
history, so the ESPN player box score of the game stands in for the final report. Players whose
did-not-play `reason` is an injury are ruled out. The candidates are the players the box score lists
for the team: the roster at tip-off, with actives and listed inactives. Each player's minutes are
a recency-weighted mean (0.85 per game) of his last 10 available games before the game, for any
team, scaled to 240 minutes with a 42-minute cap. The projected starters are the five with the
highest recent start share. Nothing else from the game is used. Two things leak: players ruled out
after the line was set count as known, and rest, personal or coach's-decision absences are not
ruled out. Upcoming games (`--live`) use ESPN's current rosters, its `/injuries` report (Out or
Doubtful) and the posted starters once ESPN has them. 2015–2026, against the box score and against
the team's previous game as played:

| | projected | previous game | rotation only, injury reasons removed |
|---|---|---|---|
| actual starters among the projected five | **90.8%** | 87.6% | 84.4% |
| all five starters right | **60.9%** | 55.8% | 44.6% |
| minutes MAE per player-game | **4.89** | 6.67 | 6.51 |
| regulars (20+ min last game) who missed the game, left out | **75%** | 0% | 20% |

The last column is the plan's rule taken literally (`--no-roster`): the team's last five games'
rotation minus players with an injury reason. ESPN gives an injury reason for only about a quarter
of the regulars who miss a game. Most of the others are not in that game's box score at all, so
the rotation-only version is worse than simply reusing the previous game.

**Season simulator** (the **Season** tab on `/nba`, `runitback nba season`, or
`simulate_season(sim, 2027)` from `runitback.nba.sim.season`). Supports seasons 2005–2040 (the
30-team, six-division era). The 82-game schedule follows the NBA formula: four games against each
division rival, four against six of the other ten conference teams and three against the other
four (rotating by season and seed), and two against every team in the other conference, with 41
home games each. Games are spread over about 170 days from opening night (the fourth Tuesday of
October), with no team playing twice in a day. Standings use the NBA tiebreakers (head-to-head,
division winner, division and conference record, point differential, then a seeded coin flip; the
record-against-playoff-teams steps are left out). From 2020-21 on, seeds 7–10 play the play-in
(7 v 8, 9 v 10, then the loser of the first game against the winner of the second). Earlier
seasons seed the top eight directly. Each conference then plays a fixed 1/8–4/5, 3/6–2/7 bracket of
best-of-seven series, with the higher seed hosting games 1, 2, 5 and 7. In the Finals, home court
goes to the better record.

Team strength is held fixed for the whole season: each team's preseason rating (*checkpoint*),
those ratings shuffled between teams (*randomized*), or league average (*neutral*). That makes
games independent, so the simulator batches games with different matchups (128 at a time) and
samples all seven games of a series at once, keeping only the games up to the fourth win. With
fixed ratings this gives the same distribution as playing the games in order. A season is 1,341
sampled games (1,230 regular season, 6 play-in and 15 × 7 playoff games).
HTTP: `POST /api/nba/seasons {season, seed, temperature, strength_mode}` starts a background job;
poll `GET /api/nba/seasons/{id}` for progress and the result.

**Releasing an NBA model**: run `runitback nba sha256 runs/nba/prod/model.pt`, attach the
checkpoint to a GitHub release tagged `nba-v0.1.0` as `runitback-nba-model-v0.1.0.pt`, then add
`"v0.1.0": ("nba-v0.1.0", "runitback-nba-model-v0.1.0.pt", "<sha256>")` to `MODELS` in
`src/runitback/nba/release.py` and set `LATEST = "v0.1.0"`. `runitback nba fetch-model` then
downloads it, and the Docker image (and so the deployed web app) includes it.

```python
from runitback.nba import Simulator, simulate_games
sim = Simulator.load("runs/nba/prod/model.pt")
r = simulate_games(sim, home="BOS", away="NYK", season=2027, n=1000, seed=0)
print(r.home_win, r.home_score_mean, r.away_score_mean, r.margin_quantiles)
```

HTTP: `POST /api/nba/simulate {home, away, season, n, before?, ratings?}`, and interactive
`POST /api/nba/games`, `POST /api/nba/games/{id}/step {play_type?, count?, until?: "possession" | "period"}`,
`POST /api/nba/games/{id}/undo`, `GET /api/nba/games/{id}`, `GET /api/nba/games/{id}/winprob`,
`GET /api/nba/teams` (teams always; seasons once a model is loaded).
Set `RUNITBACK_NBA_DATA`, `RUNITBACK_NBA_RUNS` or `RUNITBACK_NBA_CKPT` to move the defaults.


**NBA limitations:** team-level only (no players, injuries or rest); season simulations hold
team strength fixed (no in-season rating updates) and don't export synthetic training data the
way NFL seasons do; shot locations on the court are
illustrative because the model predicts a shot's value and result, not where it was taken; rare
sequences are simplified (flagrant and clear-path free throws followed by possession, fouls on
the offense during a loose ball, and coach's challenges).
