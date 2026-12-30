# NHL: player values (H2) and the wager model on them (H6)

Work package H2 (`docs/multisport/PLAN.md`) builds layer B of the NFL player model for the NHL.

- **Skaters:** each skater gets an offense and a defense value. Both come from an expected-goals adjusted plus-minus per 60 minutes, fit on shift segments.
- **Goalies:** each goalie gets goals saved above expected (GSAx).
- **Output:** each team-game gets a `pv.parquet` row in the NFL table's format, for the wager model's lineup terms (H6).

**Short answer**
- **The values look right.**
  - **Forwards:** before 2026-27 the top forwards are McDavid, MacKinnon, Matthews, the Tkachuks and Kaprizov. Bergeron and Barkov rank high on defense.
  - **Defensemen:** the top of the list is Fox, Werenski, Hutson and Hughes, with Slavin on defense alone.
  - **Goalies:** the top of the list is Shesterkin, Thompson, Vasilevskiy and Sorokin.
- **Lineup value tracks the market.** The lineup is H3's projection, with the previous game's starting goalie. The value difference uses no team history at all.
  - It correlates **0.87 with the market's moneyline logit** (2020-2026).
  - It correlates **0.26 with the goal margin**; the market correlates 0.27.
  - One goal of value is worth **0.90 goals of margin**.
  - It adds a little beyond the market: the partial correlation with the margin is **+0.044 ± 0.020**, with the market held fixed.
- **Skaters carry nearly all of it.**
  - **Previous game's starter:** the goalie column correlates 0.05 with the margin and 0.28 with the market.
  - **Actual starter** (`pv_actual.parquet`, known at puck drop): 0.045 with the margin and 0.30 with the market.
  - The goalie barely moves the margin, but the market prices the starter. Goaltending is mostly noise game to game, and GSAx shrinks hard (below).

## Reproducing

Only the code and this write-up are in git. Everything below is rebuilt from the public sportsdataverse `nhl_pbp_full` releases and the NHL API (H1):

```bash
runitback nhl download --start 2011 --end 2027
runitback nhl events --start 2011 --end 2027
runitback nhl lineups                                   # H3: projected_lineups.parquet
runitback nhl player-values --start 2011 --end 2026     # segments / shots, then player_values/nhl/
python scripts/nhl_player_values.py tune --lam 30 100 300 1000 3000   # the penalty table below
python scripts/nhl_player_values.py goalies             # the goalie shrinkage table
runitback-wager nhl download --first_season 2020 --output_file data/nhl/wager_games.csv \
    --cache_dir data/nhl/nhl_cache                      # the market lines for the report
python scripts/nhl_player_values.py report              # segment checks, top players, pv vs margin / market
```

For live predictions, the upcoming games get a row too, and a rebuild refits only the new weeks:

```bash
runitback nhl lineups --live                            # + projected_lineups_upcoming.parquet: today and tomorrow
runitback nhl player-values --start 2011 --end 2027 \
    --upcoming data/nhl/processed/projected_lineups_upcoming.parquet \
    --reuse player_values/nhl                           # an earlier build's final weekly fits
```

- **Upcoming games** are projected like the others: each team's last game in the events, with that game's starter
  in net. The game's own starter isn't known yet, so there is no `pv_actual` row for it. A game uses the fit for its
  week (on everything before its Monday).
- **Reuse:** a week's fit is final once the segments reach its Monday; refitting it then gives the same values
  (`tests/nhl/test_player_values.py`). Only reuse fits built with the same settings and seasons; after changing
  either, build without `--reuse`.

- **Run time:** `player-values` takes about 1.5 hours on 2 cores.
  - It builds 11.8M segment rows (2011-2026).
  - It fits 446 weeks (2013-2026).
- **Outputs:**

| file | contents |
|---|---|
| `pv.parquet` | leak-free: the previous game's starting goalie |
| `pv_actual.parquet` | the game's actual starter |
| `fits.parquet`, `goalie_fits.parquet` | every weekly fit (`before`: the Monday it was fit before; `final`: the data had reached that Monday), so another lineup projection doesn't need a refit (`game_table(fitted=...)`), and a later build reuses the final weeks (`--reuse`) |
| `usage.json` | minutes per slot and shots per starter, by season |
| `values_latest.csv` | the latest fit's values |

## Setup

- **Shift segments** (`runitback.nhl.player_values.season_segments`).
  - **What a segment is:** a run of events within one period with the same ten skaters and two goalies on ice.
  - **Where it ends:** at the next segment's start, or at the period's last event.
  - **What is kept:** segments with positive length, both goalies in, and 3-5 skaters a side. Empty-net time and the shootout are dropped.
  - **Two rows per segment**, one for each team attacking.
    - The target is that team's expected goals per 60, using the release's `xg` on unblocked shots.
    - Each row is weighted by its minutes.
- **The fit** (on `runitback.core.player_values`).
  - **Coefficients:** an offense coefficient for each attacking skater and a defense coefficient for each defending skater.
  - **Controls:** home offense; strength (n-on-m, 9 codes); how the segment started (on the fly, or an offensive / neutral / defensive zone faceoff); the score (clipped at ±3); season.
  - **Ridge:** penalty 300, with each row weighted by minutes times 0.7 per season back. The window is four seasons plus the current one.
- **S2 core change.** `APMConfig` gains two fields. Both default off, and the NFL's values are identical (test below).
  - `weight`: a per-event weight column, here minutes.
  - `count_weight`: the replacement threshold counts that weight instead of events.
  - The threshold is in minutes because segments got about a third shorter in 2023, when the shift data got finer. An event count would have moved every player's replacement status.
- **Groups F / D** come from the NHL API position.
  - Players with under 100 minutes on ice in the window share a replacement coefficient for their side and group.
  - A player's value is his coefficient over that level; defense is sign-flipped so that higher is better.
- **Goalies: GSAx per unblocked shot faced.**
  - Each shot scores `xg − goal`, minus that season's mean, using only shots before the cut-off.
  - Shots are decayed like the skaters' minutes.
  - Values are shrunk toward the league mean with 6,000 pseudo-shots (`core.shrunk_rates`). Unknown goalies sit at the mean.
  - A replacement level below the mean was worse out of sample (table below).
- **Goals per game through slots.**
  - **Skaters:** value per 60 × the time on ice of the player's slot, divided by 60. The slot is the k-th forward or defenseman of the team by TOI, averaged over the previous season.
    - Usage (2026, from 2025): the top forward plays 20.0 minutes and the 12th 8.2; the top defenseman plays 23.7 and the 6th 13.3.
  - **Goalie:** GSAx per shot × the unblocked shots a starter faced per game the previous season (40.8).
- **Leak-free and weekly.**
  - Every Monday from 2013 on is fit on the segments and shots before it, and each game uses its week's fit.
  - The tests check that changing every segment on or after a cut-off leaves its fit identical.
- **Projected lineups from H3** (`runitback.nhl.data.lineups`, `from_projected`). Each team-game uses H3's projected 12+ forwards and 6+ defensemen, ranked into slots.
  - `pv.parquet` takes H3's `goalie_prev`: the previous game's starter, known before the game.
  - `pv_actual.parquet` takes `goalie_actual`. That is the starter as known at puck drop, which H3 documents as a leak for anything earlier. Use it only for questions that assume the confirmed starter.
  - Without `projected_lineups.parquet`, `player-values` falls back to the previous game's lineup.

### The lineup table (`pv.parquet`)

There is one row per team-game, keyed by `game_id` and `team`.
- `game_id` is a string.
- `team` is the wager model's team key: Atlanta→WPG, Arizona/Phoenix→UTA.
- The columns follow `runitback.wager.nhl.lineup.LINEUP`:

| columns | meaning | sign on the total |
|---|---|---|
| `_pv_0`, `_pv_1` | F, D offense: the projected lineup's goals per game over replacement | + |
| `_pv_2`, `_pv_3` | F, D defense | − |
| `_pv_4` | starting goalie, GSAx per game | − |
| `_pv_5`, `_pv_6`, `_pv_7` | offense / defense / goalie change vs the previous game's lineup | |
| `_pv_8 .. _pv_12` | each group's change vs the mean of the team's last 10 lineups | |

- **`_pv_7` in `pv.parquet`:** it is always 0, because the previous starter is by definition the previous game's goalie.
- **`_pv_7` in `pv_actual.parquet`:** it is non-zero in 48% of team-games (sd 0.057 goals).
- **Registration:** the layout isn't registered on the NHL `Sport` yet. H6 does that when it adds the `pvc` arms.

## Checks

**Segments.** Each season has 59-60 fitted minutes per game. The rest is empty-net time and dropped segments.

| season | games | segments | seconds each | xG per team-game | goals / xG |
|---|---|---|---|---|---|
| 2011 | 1318 | 349,076 | 13.6 | 3.61 | 0.71 |
| 2014 | 1322 | 356,208 | 13.4 | 3.51 | 0.71 |
| 2019 | 1358 | 356,754 | 13.6 | 3.81 | 0.71 |
| 2022 | 1401 | 446,152 | 11.2 | 3.69 | 0.76 |
| 2023 | 1400 | 551,180 | 9.1 | 3.83 | 0.74 |
| 2024 | 1400 | 537,854 | 9.1 | 3.53 | 0.76 |
| 2025 | 1398 | 548,609 | 9.0 | 2.84 | 0.93 |
| 2026 | 1394 | 542,635 | 9.1 | 3.03 | 0.89 |

There are three data facts to know about:
- **2015 (2014-15) is missing** from the release (H1).
- **Segments are shorter from 2023.** The shift data is finer, so there are more, shorter segments for the same minutes. Weighting by minutes makes this neutral.
- **The release's xG changed scale in 2025:** goals per xG went from 0.71 to about 0.9.
  - The per-season controls absorb the level.
  - Goalie GSAx removes each season's mean.
  - Skater values are relative within the window, but a window that spans 2025 mixes the two scales.

**Tuning.** Each setting is fit on everything before a season and predicts that season's segments. The score is the minutes-weighted out-of-sample reduction in squared error vs a constant, × 1e-4, averaged over 2023-2026.

| penalty | window | decay | replacement minutes | gain |
|---|---|---|---|---|
| 30 | 4 | 0.85 | 300 | 1.064 |
| 100 | 4 | 0.85 | 300 | 1.104 |
| 300 | 4 | 0.85 | 300 | 1.124 |
| 1,000 | 4 | 0.85 | 300 | 1.067 |
| 3,000 | 4 | 0.85 | 300 | 0.900 |
| 10,000 | 4 | 0.85 | 300 | 0.611 |
| 300 | 2 / 3 | 0.85 | 300 | 1.061 / 1.099 |
| 300 | 4 | 0.5 / 0.7 | 300 | 1.098 / 1.124 |
| 300 | 4 | 0.7 | 30 | 1.327 (2023-26: 1.716 / 1.494 / 0.952 / 1.147) |
| **300** | **4** | **0.7** | **100** | **1.263 (1.426 / 1.377 / 1.036 / 1.214)** |
| 300 | 4 | 0.7 | 600 | 1.036 |
| 1,000 | 4 | 0.7 | 100 | 1.157 |

- **Why 100 minutes and not 30:** 100 is better in the two latest seasons. 30 wins the mean only on 2023-24, when the new shift data came in.
- **Noise:** a segment is mostly noise, so the comparison is between settings, not an absolute fit.

**Goalie shrinkage.** The score is the out-of-sample MSE reduction of each shot's `xg − goal` (season mean removed) vs zero, × 1e-4, averaged over 2022-2026.

| pseudo-shots | 500 | 1,500 | 3,000 | **6,000** | 12,000 |
|---|---|---|---|---|---|
| gain | −0.050 | 0.011 | 0.027 | **0.029** | 0.023 |

- With a replacement level below the mean for low-shot goalies, every setting was negative.
- A starter's GSAx is real, but it is small next to the per-shot noise. 6,000 shots is about two seasons of a starter's workload.

**Top and bottom of the latest fit** (before 2026-27). Goals per game is the value in the top slot: 20 minutes for a forward, 23.7 for a defenseman, 40.8 shots for a goalie.

| player | group | offense / 60 | defense / 60 | goals per game |
|---|---|---|---|---|
| Connor McDavid | F | +1.49 | +0.36 | +0.61 |
| Patrice Bergeron | F | +0.92 | +0.77 | +0.56 |
| Nathan MacKinnon | F | +1.54 | +0.06 | +0.53 |
| Auston Matthews | F | +1.26 | +0.33 | +0.53 |
| Matthew Tkachuk | F | +1.33 | +0.18 | +0.50 |
| Kirill Kaprizov | F | +1.01 | +0.47 | +0.49 |
| Aleksander Barkov | F | +0.87 | +0.53 | +0.47 |
| Adam Fox | D | +0.89 | +0.82 | +0.67 |
| Zach Werenski | D | +0.73 | +0.52 | +0.50 |
| Lane Hutson | D | +0.75 | +0.48 | +0.48 |
| Quinn Hughes | D | +0.65 | +0.55 | +0.47 |
| Jaccob Slavin | D | +0.14 | +0.95 | +0.43 |
| Travis Boyd (last F) | F | −0.07 | −0.27 | −0.11 |
| Victor Mancini (last D) | D | −0.22 | −0.15 | −0.15 |

- **Bergeron:** he retired in 2023 but is still in the window (2023 is weighted 0.7³). Lineups use only players who are projected to dress, so he no longer appears in any `pv.parquet` row.

| goalie | shots in window | GSAx per shot | per game |
|---|---|---|---|
| Igor Shesterkin | 13,520 | +0.0046 | +0.19 |
| Logan Thompson | 8,980 | +0.0042 | +0.17 |
| Andrei Vasilevskiy | 13,643 | +0.0036 | +0.15 |
| Ilya Sorokin | 12,400 | +0.0035 | +0.14 |
| Connor Hellebuyck | 13,797 | +0.0025 | +0.10 |
| Samuel Ersson (last) | 5,138 | −0.0035 | −0.14 |

**Lineup value vs the game.**
- **What is compared:** each game's projected-lineup value difference (home − away), summed over the five level columns, against the margin of regulation and overtime goals. A shootout game counts as 0.
- **"Margin per value":** the slope of the margin on the difference.
- **Win rates:** the home win rate in the top vs the bottom third of the difference.
- **Previous game's starter** (`pv.parquet`):

| season | games | corr with margin | skaters | goalie | margin per value | home win, top / bottom third |
|---|---|---|---|---|---|---|
| 2013 | 806 | 0.134 | 0.124 | 0.060 | 0.61 | 0.651 / 0.480 |
| 2014 | 1322 | 0.236 | 0.231 | 0.050 | 0.90 | 0.660 / 0.449 |
| 2016 | 1320 | 0.160 | 0.161 | 0.020 | 0.71 | 0.598 / 0.452 |
| 2017 | 1317 | 0.200 | 0.202 | 0.022 | 0.89 | 0.654 / 0.481 |
| 2018 | 1354 | 0.142 | 0.142 | 0.023 | 0.68 | 0.645 / 0.467 |
| 2019 | 1358 | 0.169 | 0.172 | −0.013 | 0.73 | 0.620 / 0.437 |
| 2020 | 1211 | 0.150 | 0.144 | 0.045 | 0.67 | 0.599 / 0.465 |
| 2021 | 952 | 0.281 | 0.281 | 0.051 | 1.08 | 0.672 / 0.406 |
| 2022 | 1400 | 0.310 | 0.305 | 0.121 | 1.14 | 0.679 / 0.355 |
| 2023 | 1400 | 0.322 | 0.322 | 0.086 | 1.01 | 0.660 / 0.353 |
| 2024 | 1400 | 0.287 | 0.283 | 0.106 | 0.99 | 0.657 / 0.405 |
| 2025 | 1397 | 0.208 | 0.206 | 0.074 | 0.87 | 0.689 / 0.451 |
| 2026 | 1394 | 0.183 | 0.189 | 0.001 | 0.83 | 0.617 / 0.460 |
| **all** | **16631** | **0.226** | **0.225** | **0.051** | **0.90** | **0.647 / 0.433** |

**Against the market** (2020-2026: moneylines from `runitback-wager nhl download`, vig removed, as a home-win logit; the total line):

| season | games | pv diff vs market | skaters | goalie | market vs margin | pv diff vs margin | pv total vs total line | pv total vs goals |
|---|---|---|---|---|---|---|---|---|
| 2020 | 1210 | 0.773 | 0.759 | 0.142 | 0.191 | 0.150 | 0.205 | 0.104 |
| 2021 | 951 | 0.859 | 0.850 | 0.221 | 0.282 | 0.278 | 0.123 | 0.048 |
| 2022 | 1400 | 0.888 | 0.878 | 0.320 | 0.319 | 0.310 | 0.505 | 0.108 |
| 2023 | 1400 | 0.926 | 0.915 | 0.327 | 0.325 | 0.322 | 0.287 | 0.070 |
| 2024 | 1398 | 0.880 | 0.868 | 0.334 | 0.293 | 0.286 | 0.117 | 0.053 |
| 2025 | 1397 | 0.866 | 0.852 | 0.338 | 0.247 | 0.208 | 0.444 | 0.069 |
| 2026 | 1394 | 0.821 | 0.814 | 0.200 | 0.200 | 0.183 | 0.339 | 0.089 |
| **all** | **9150** | **0.868** | **0.858** | **0.281** | **0.271** | **0.257** | **0.129** | **0.050** |

- **Partial correlation** of the pv difference with the margin, the market logit held fixed: **+0.044 ± 0.020** (95%, 9,150 games).
- **Actual starter** (`pv_actual.parquet`):
  - margin 0.226 overall, the same as the previous starter;
  - market 0.875 (goalie 0.295);
  - total line 0.134;
  - partial correlation +0.043 ± 0.020.
- **Starter choice:** knowing the actual starter moves the goalie column's market correlation up (0.28 → 0.30, and 0.20 → 0.29 in 2026), but it doesn't help predict the margin.

**What this means:**
- **Side:** the lineup's value is close to a market-quality power rating for the side. The margin correlation is about the market's (0.26 vs 0.27).
- **Totals:** the pv total is weak. It correlates 0.13 with the total line and 0.05 with goals.
  - Expected-goals adjusted plus-minus is built for differentials.
  - The total also depends on the xG scale break and on the season level, which the values remove.
  - H6's wager model has its own totals history, so the `_pv_*` columns mainly carry the side.
- **Comparison with other sports:** the NBA's 0.40 margin correlation and the NFL's 0.40 are higher, but hockey margins are much noisier. The market itself reaches only 0.27.

## Next steps

1. **H6 (below):** the wager model on these values, with the swap test.
2. **xG scale:** rescale the release's 2025+ xG to the earlier level (or refit an in-house xG). That would let windows spanning 2025 compare like with like and may help the pv total.
3. **Better values:**
   - a box-score or junior/AHL prior for rookies, who sit at replacement until 100 minutes;
   - separate power-play and penalty-kill values (today strength is only a control).

## The wager model on the player values (H6)

Work package H6 (`docs/multisport/PLAN.md`): the NHL wager transformer (`runitback.wager`, the S4b port) with H2's
player values on H3's projected lineups, walk-forward over 2022–2026. Does it beat the box-score production model on
the moneyline and the total, and does changing a starter (a forward, a defenseman or the goalie) move its
prediction the right way?

**Short answer: prod_pvc_e4 passes the promotion bar on both markets, and the swap test passes at every position.**
Over 2022–2026 (6,990 games with a moneyline, 6,843 with a total), `prod_pvc_e4` vs `prod_e4`:
- **Moneyline:** **−0.0006 ± 0.0004** Brier. Its CI clears 0.
- **Total:** **−0.0003 ± 0.0003**. Within the noise, and not worse.
- **By season:** better in 2022–2025 (2025 by −0.0000), +0.0004 on the moneyline in 2026.

The players close about a sixth of the model's gap to the market on the moneyline: +0.0039 → +0.0033 Brier over the
closing line's 0.2334. On the puck line the gap goes +0.0039 → +0.0034 (ROI betting every disagreement −4.9% →
−4.4%, about the vig). Every one of the 12 swaps (F, D and G × best / worst / replacement / out) moves the 2026
margin and win probability the same way as the value in 100% of games.

Knowing the confirmed starting goalie (`prod_pvc_actual_e4`, H3's leak) is worth about the same on the moneyline
(−0.0006 ± 0.0004), and more where the lineup moved (−0.0011 ± 0.0010 vs −0.0007 ± 0.0011). That is what a live
starting-goalie feed could add.

Results are from run [47696443989](https://github.com/mefortunato/runitback/actions/runs/47696443989), on the
two-way moneylines ("The moneylines: three-way prices, fixed" below). The earlier run on the three-way prices,
[46874456462](https://github.com/mefortunato/runitback/actions/runs/46874456462), had nearly the same paired deltas
(moneyline −0.0005 ± 0.0005, total −0.0002 ± 0.0003), so the conclusion holds.

**The first run had the market's moneylines on the wrong team.** That was #116's line orientation compared ESPN's
team ids with the NHL's own; #121 fixed it. Run 46558698357 trained every arm on the flipped moneylines (market
moneyline Brier 0.298). Its paired deltas were close to these (moneyline −0.0005 ± 0.0004, total −0.0005 ± 0.0003),
but its "vs market" numbers were meaningless. Everything below is from the rerun on the corrected lines.

### Setup

- **Walk-forward, 2022–2026** (5 folds, about 1,400 games each). For each test season S the wager model sees only games
  before S; the player values are refit weekly on the segments and shots before each game's Monday (H2).
- **H5 is not merged**, so there are no foundation folds: the arms are `prod` and `prod_pvc` (the issue's fallback);
  `pbp32` / `pbp32_pvc` wait for H5.
- **Arms** (`experiments/nhl/wager.yaml`):
  - `prod`: the S4b box-score production model, the baseline.
  - `prod_pvc`: + each group's (F / D offense and defense, the starting goalie) change in projected-lineup value vs
    the team's last 10 lineups, through sign-constrained additive terms on the margin and the total (the NFL's and
    NBA's `pvc`). The levels enter through the history tokens. **Leak-free:** the starting goalie is the previous
    game's (`pv.parquet`).
  - `prod_pvc_actual`: the same with the game's actual starting goalie (`pv_actual.parquet`), known at puck drop.
    That is H3's documented leak, so this arm is **not a promotion candidate**: it measures what knowing the
    confirmed starter is worth, the upper bound of a live starting-goalie feed.
  - `_e4`: 4 seeds averaged. Promotion compares `_e4` with `_e4`.
- **Markets:** moneyline and total. The NHL model has no puck-line (spread) head, so there is no spread row; the
  report scripts now skip a market the sport does not predict.
- **Ensembles in parallel jobs**, as the WNBA's (W2): each `_e4` cell trains its four members in four jobs
  (`scripts/wager_arm.py --member i`) and a fifth assembles them and replays the season (`--members`), the same
  CSV as the one-job cell (`tests/wager/test_split.py`).
- **Swap test** (`scripts/nhl_lineup_swap.py`): `prod_pvc_e4` for 2026 (assembled from its 2026 members), every 2026
  game re-predicted with one change to the home team's projected lineup: the top-ranked forward, the top
  defenseman or the starting goalie replaced by the group's best / worst regular (skaters: offense + defense xG per
  60 in the fit before the season, at least 1,500 minutes on ice in the window; goalies: GSAx per shot, at least
  3,000 shots), by a replacement-level skater (a league-average goalie), or ruled out (a skater: everyone below him
  in his group moves up a slot; the goalie: the team's backup, the other goalie with the most starts in its last
  10 games). The change goes into the game's `_pv_*` row through the week's values, the same weekly fits
  `pv.parquet` was built from. A position passes when the margin and the win probability move with the value in
  every game where it moved by more than 0.01 goals.

- **Input fixes found while rebuilding H1–H2 from source** (the sources changed since H2 ran):
  - **The NHL stats API now returns at most 100 rows a request** (it ignores `limit=-1`), so the player table had
    about 320 players a season instead of ~1,350, and every other player on ice fell back to forward (defensemen
    included). `download_players` pages through with `start` up to the response's `total`; 18 players on ice are
    left without a position (2011–2027), against ~1,900 before.
  - **The play-by-play release has one game (2013020971) with the score on 4 of its 316 rows**, which crashed
    `normalize`. The game is left out (every other game is unchanged).
  - `runitback nhl player-values` exited with an error after writing its files (it reported an attribute the NHL's
    values don't have).
  - **Memory:** a weekly fit peaks at about 7.3 GB on the 12.8M segment rows, so the workflow fits one week at a
    time (two ran a 16 GB machine out of memory).

### Wager performance

Paired Brier difference vs the baseline (negative is better) ± 95% CI half-width; a config passes when the CI's upper
end is at most 0 ("not significantly worse"). "vs market": Brier minus the closing moneyline's (no-vig), ± 95% CI.

**4 seeds vs `prod_e4` (the promotion comparison):**

| config | moneyline Brier | Δ moneyline | vs market | total Brier | Δ total | margin RMSE |
|---|---|---|---|---|---|---|
| `prod_e4` | 0.2373 | | +0.0039 ± 0.0011 | 0.2522 | | 2.55 |
| `prod_pvc_e4` | 0.2367 | **−0.0006 ± 0.0004** | +0.0033 ± 0.0011 | 0.2519 | **−0.0003 ± 0.0003** | 2.54 |
| `prod_pvc_actual_e4` (leak) | 0.2366 | −0.0006 ± 0.0004 | +0.0033 ± 0.0010 | 0.2520 | −0.0001 ± 0.0003 | 2.54 |
| market (closing line) | 0.2334 | | | | | 2.52 |

**Puck line** (`handicap_summary`, the same games; "vs market": the model's cover-probability Brier minus the
puck line's no-vig prices', ± 95% CI; ROI: bet every disagreement at the posted price):

| config | puck line vs market | ROI | O/U record |
|---|---|---|---|
| `prod_e4` | +0.0039 ± 0.0013 | −4.9% | 51.3% |
| `prod_pvc_e4` | +0.0034 ± 0.0013 | −4.4% | 51.4% |
| `prod_pvc_actual_e4` (leak) | +0.0033 ± 0.0013 | −5.0% | 51.5% |

The puck-line gap to the market is the moneyline's, as the model-free checks below predict, and the bets lose about
the vig. Neither the model nor the players beat the closing line.

**1 seed vs `prod`:**

| config | moneyline Brier | Δ moneyline | total Brier | Δ total |
|---|---|---|---|---|
| `prod` | 0.2374 | | 0.2525 | |
| `prod_pvc` | 0.2367 | −0.0007 ± 0.0006 | 0.2519 | −0.0006 ± 0.0004 |

**Moneyline Δ Brier by season:**

| season | `prod_pvc_e4` | `prod_pvc_actual_e4` | `prod_pvc` (1 seed) |
|---|---|---|---|
| 2022 | −0.0018 | −0.0018 | −0.0018 |
| 2023 | −0.0008 | −0.0010 | −0.0017 |
| 2024 | −0.0007 | −0.0006 | −0.0005 |
| 2025 | −0.0000 | −0.0002 | +0.0002 |
| 2026 | +0.0004 | +0.0005 | +0.0005 |

The gain shrinks season by season. 2026 is the only season that gets worse, and it's within one season's noise; it
is also when the release's xG scale changed (2025+, see Next steps).

**Where the lineup moved** (`scripts/lineup_report.py`, vs `prod_e4`; `rotation_moved` = games in the top quarter of
the sum of |change| in projected-lineup value, `steady` = the bottom half):

| market | config | all | rotation_moved | steady |
|---|---|---|---|---|
| moneyline | `prod_pvc_e4` | −0.0006 ± 0.0004 (6,990) | −0.0007 ± 0.0011 (2,030) | −0.0003 ± 0.0004 (3,232) |
| moneyline | `prod_pvc_actual_e4` | −0.0006 ± 0.0004 | −0.0011 ± 0.0010 | −0.0003 ± 0.0004 |
| total | `prod_pvc_e4` | −0.0003 ± 0.0003 (6,843) | −0.0005 ± 0.0006 (1,991) | −0.0002 ± 0.0004 (3,158) |
| total | `prod_pvc_actual_e4` | −0.0001 ± 0.0003 | −0.0002 ± 0.0006 | −0.0001 ± 0.0004 |

The moneyline gain sits where the lineup moved, and most of all with the actual starter: the starting goalie is the
part of the lineup that the previous-game projection can't see coming.

### Swap test

`prod_pvc_e4` for 2026 (assembled from its four 2026 members), 1,394 games, one change to the home team's projected
lineup. Δ is the mean change (home value in goals, home margin in goals, home win probability, total goals) ± 95% CI.

| group | change | regular | games | Δ value | Δ home margin | Δ home win | Δ total | right way |
|---|---|---|---|---|---|---|---|---|
| F | best | Connor McDavid | 1350 | +0.279 | +0.166 ± 0.003 | +0.0252 ± 0.0004 | +0.020 ± 0.000 | 100% |
| F | worst | Travis Boyd | 1394 | −0.304 | −0.180 ± 0.003 | −0.0275 ± 0.0005 | −0.010 ± 0.001 | 100% |
| F | replacement | | 1394 | −0.243 | −0.144 ± 0.003 | −0.0220 ± 0.0005 | −0.012 ± 0.001 | 100% |
| F | out | | 1394 | −0.142 | −0.085 ± 0.003 | −0.0129 ± 0.0005 | −0.010 ± 0.001 | 100% |
| D | best | Adam Fox | 1365 | +0.291 | +0.173 ± 0.003 | +0.0262 ± 0.0004 | +0.009 ± 0.001 | 100% |
| D | worst | Ryan Lindgren | 1359 | −0.265 | −0.157 ± 0.003 | −0.0240 ± 0.0004 | −0.021 ± 0.001 | 100% |
| D | replacement | | 1394 | −0.182 | −0.108 ± 0.003 | −0.0165 ± 0.0005 | +0.005 ± 0.001 | 100% |
| D | out | | 1394 | −0.123 | −0.073 ± 0.003 | −0.0112 ± 0.0004 | +0.001 ± 0.001 | 100% |
| G | best | Igor Shesterkin | 1366 | +0.170 | +0.101 ± 0.002 | +0.0154 ± 0.0003 | −0.018 ± 0.000 | 100% |
| G | worst | Philipp Grubauer | 1381 | −0.126 | −0.075 ± 0.002 | −0.0114 ± 0.0003 | +0.013 ± 0.000 | 100% |
| G | replacement | | 1394 | −0.024 | −0.014 ± 0.002 | −0.0022 ± 0.0003 | +0.003 ± 0.000 | 100% |
| G | out (backup) | | 1364 | −0.027 | −0.016 ± 0.003 | −0.0024 ± 0.0005 | +0.003 ± 0.001 | 100% |

**Every position, the goalie included, moves the prediction the right way.**
- **Margin:** the model passes about 0.59 goals of margin per goal of value (≈ 0.09 of win probability per goal) at
  every position.
- **Total:** a better goalie lowers it and a worse one raises it; a better skater raises it (offense) or barely moves
  it (a defenseman's value is mostly defense).
- **Goalie example:** going from Shesterkin to Grubauer in goal is about 0.30 goals of value: 0.18 goals of margin
  and 2.7 points of win probability.

### Reproducing

Run `NHL wager experiment` from the Actions tab, or push a change to `experiments/nhl/wager.yaml` or the workflow on
a `claude/**` branch. Its `games` job downloads the games, box scores and lines (`runitback-wager nhl download`:
about 9,000 ESPN odds requests in one job; if ESPN starts refusing a runner, fetch the lines a season per job as
Train predictions does for college basketball), and its `values` job runs `runitback nhl download`, `events`,
`lineups` and `player-values` (1h42 in run 46558698357: one weekly fit at a time, since each needs about 7 GB). One cell locally: `python scripts/wager_arm.py prod_pvc_e4 2025
--sport nhl --experiment experiments/nhl/wager.yaml` (with `data/nhl/games.csv` and `player_values/nhl/` in place).

## The puck line

The NHL has no point spread. Its handicap is the **puck line**: the favorite gives 1.5 goals (rarely 2.5), and both
sides are priced like moneylines (favorite −1.5 at about +180, underdog +1.5 at about −220). It is now scored as a
market of its own in every backtest, the deployed app's Performance page included.

**Setup** (`runitback.wager.handicap`; `GameSchema.market_handicap` / `market_handicap_odds`, the NHL's `puck_line`
and its two prices from ESPN's odds API).
- **Model:** P(a side covers) = P(margin > line) from the model itself (`Predictor`'s `handicap_prob`): a normal
  around its margin with the residual spread fit at training (the rule that prices a point spread's cover), or its
  score distribution where it predicts one. Nothing from the market goes in, and nothing from the game's own season
  beyond what the walk-forward already allows.
- **Market:** the line's two prices with the margin removed (proportional no-vig).
- **Scores** (`handicap_summary`): Brier of the home side covering, model and market on the same games, the paired
  difference with its 95% CI, and a betting record: bet the side whose model probability beats the market's by more
  than 0 / 2 / 5 / 10 points, at the posted price. `ablation_table` adds "puck line vs market" and "puck line ROI"
  columns for the NHL.
- **Stored backtests:** seasons cached before this (the app's backtest store) get `handicap_prob` from each
  season's residual spread recovered from its rows (win prob = Φ(margin / σ)), which is exact for a model without a
  score distribution (`tests/wager/test_handicap.py`). The served models' predictions are unchanged, so no season is
  retrained (`EQUIVALENT_CODE`).

**Why not the moneyline.** A first version fit P(win by 2+) as a curve on the market's moneyline win probability. It
was dropped because **ESPN's archived NHL moneylines before 2024-25 were mostly not two-way prices**, as the games
table first read them. That is now fixed ("The moneylines" below), but the puck line doesn't need the moneyline either way.

**Model-free checks** (one row per game; each season's σ from the seasons before it):

| season | normal on the market's win prob | the puck line's own prices |
|---|---|---|
| 2025 | 0.2388 | 0.2375 |
| 2026 | 0.2152 | 0.2160 |

- The table uses the two seasons with clean moneylines. A normal around the margin that the moneyline implies prices
  the puck line about as well as the puck line's own prices do.
- So the model's puck-line probability is mostly its win probability.
- A model that beats the moneyline should also beat the puck line.

**Elo baseline, 2022-2026** (`runitback-wager nhl backtest --family elo`; a sanity check of the pipeline, not the
production model):

| season | games | Brier model | Brier market | model − market | ROI, every disagreement |
|---|---|---|---|---|---|
| 2022 | 1,379 | 0.2478 | 0.2402 | +0.0076 ± 0.0038 | −6.2% |
| 2023 | 1,380 | 0.2401 | 0.2350 | +0.0051 ± 0.0036 | −6.5% |
| 2024 | 1,382 | 0.2348 | 0.2317 | +0.0030 ± 0.0030 | −5.3% |
| 2025 | 1,379 | 0.2423 | 0.2375 | +0.0047 ± 0.0032 | −9.0% |
| 2026 | 1,377 | 0.2166 | 0.2160 | +0.0006 ± 0.0028 | −1.3% |
| all | 6,897 | 0.2363 | 0.2321 | +0.0042 ± 0.0015 | −5.7% |

- The favorite covered −1.5 in 38.5% of games.
- Elo is worse than the market and loses about the vig (the two prices' overround is 1.04), as it should.
- **Production model** (`prod_e4`, run 47696443989): +0.0039 ± 0.0013 vs the market, ROI −4.9%; with the player
  values (`prod_pvc_e4`) +0.0034 ± 0.0013, −4.4% ("Wager performance" above). Closer than Elo, still behind the
  closing line. The deployed model's numbers are on the app's Performance page and in `meta.json`.

## The moneylines: three-way prices, fixed

**What was wrong.** Through 2023-24, the books ESPN lists first for the NHL (DraftKings, Bet365, Unibet, Holland
Casino, Titanbets) put the **60-minute three-way line** in the moneyline field: home win in regulation / tie after
regulation / away win in regulation. ESPN keeps only two of its three prices, and the games table took them as the
moneyline.

- **What the prices look like:** both sides plus money (2021-22, WSH vs NYR: DraftKings WSH +120 / NYR +180). The two
  implied probabilities add up to about 0.83.
- **NHL games don't end tied** (the shootout since 2005-06). The "tie" is a game level after 60 minutes, about 22% of
  games: the missing ~0.17 plus a three-way margin.
- **The prices track regulation wins, not wins.** On the broken games:

| home price's implied prob | home won in regulation | home won |
|---|---|---|
| 0.33 | 0.30 | 0.40 |
| 0.48 | 0.43 | 0.55 |
| 0.66 | 0.63 | 0.75 |

**The fix** (`espn._two_way_moneyline`). The moneylines come from the most preferred book whose two prices are a
two-way market: implied probabilities adding up to 0.995-1.15.
- **Placeholders:** a −110 / −110 pair is passed over when another two-way book is more than 5 points from even. It
  is usually a real pick'em, but sometimes a placeholder (ESPN BET −110 / −110 while Caesars had +118 / −140).
- **Who supplies the moneyline now:** Caesars (2020-2022), ESPN BET (2023-2025), DraftKings and ESPN BET (2026).
  Caesars, MGM, Westgate and ESPN BET had two-way prices in all 60 broken games sampled.
- **Re-download:** the NHL's odds cache moved to `odds_v2_<season>.json`, so lines parsed by the old rule are fetched
  again.
- **No modeled ties needed:** converting the three-way prices to a win probability would need the missing tie price,
  and every season has a book with real two-way prices.

| season | games | overround (median), before → after | blind bet on both sides, ROI before → after | market Brier before → after |
|---|---|---|---|---|
| 2020 | 1,212 | 0.816 → 1.036 | +16.8% → −2.8% | 0.2448 → 0.2436 |
| 2021 | 952 | 0.812 → 1.035 | +22.8% → −4.5% | 0.2319 → 0.2319 |
| 2022 | 1,401 | 0.829 → 1.036 | +19.9% → −4.9% | 0.2253 → 0.2260 |
| 2023 | 1,400 | 0.836 → 1.041 | +21.0% → −4.4% | 0.2328 → 0.2323 |
| 2024 | 1,400 | 0.852 → 1.040 | +16.6% → −4.7% | 0.2321 → 0.2321 |
| 2025 | 1,398 | 1.040 (unchanged) | −4.6% | 0.2325 |
| 2026 | 1,394 | 1.043 (unchanged) | −3.4% | 0.2439 |

- **The market's Brier score barely moves:** the three-way prices still ranked teams nearly as well, once rescaled.
- **The prices change a lot.** The moneyline betting records were wrong before the fix: a blind bet "won" about 20%.
  So were the past-line market tokens the production model learns from.
- **Retrain:** the NHL's backtest seasons are rerun (no `EQUIVALENT_CODE` entry for the NHL). The H6 tables above
  were scored on the old lines and are redone by the NHL wager experiment run.

## The weekly values' solver

`--solver exact` (`runitback.core.exact_values`) solves the same ridge by its normal equations, adding each
week's segments to per-season sums. `nhl-solver-experiment.yml` (run 52660917090, 2022-2026, `prod_pvc_e4`,
4 seeds) compares it with production's LSQR, which stops at its tolerance. The values step took 283 s
against 8,077 s. Skater values moved by a median of 0.0065 per 60 (99th percentile 0.034, max 0.14;
their standard deviation is 0.197).

| exact − LSQR, paired Brier (95% CI) | games | Δ |
|---|---|---|
| moneyline | 6,990 | -0.0000 ± 0.0001 |
| total | 6,843 | +0.0002 ± 0.0001 (worse) |

The swap test moves the right way for every position with both, by nearly the same amounts.

A second run (52697707331, LSQR rerun as its baseline) tried `--solver stopped` (conjugate gradients on the
same weekly sums, stopped where LSQR would) and an exact solve with twice the penalty (`--lam 600`). On
2016-2021 segments, before the backtest, the out-of-sample squared-error gain was 0.544 for LSQR, 0.541
stopped, 0.534 exact and 0.525 at 600 (higher is better).

| minus LSQR, paired Brier (95% CI) | moneyline (6,990) | total (6,843) |
|---|---|---|
| stopped | +0.0000 ± 0.0001 | +0.0001 ± 0.0001 |
| exact, penalty 600 | +0.0001 ± 0.0001 | +0.0000 ± 0.0001 |

The swap test moves the right way for every position in both; the doubled penalty shrinks skater effects by
about 10-15%. Stopped skater values differ from LSQR's by a median of 0.0006 per 60 (99th percentile 0.020).

**Production** (the default of `runitback nhl player-values`): `--solver stopped`.
