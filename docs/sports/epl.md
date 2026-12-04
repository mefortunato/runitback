# Premier League

`runitback.wager.epl` is the data ingest and the schema for the English Premier League's game-level wager
model; the plan for the models is `docs/epl/PLAN.md` (branch `claude/epl-plan-draws-transformer`). Football
has three outcomes (about 25% of games are draws), so its schema turns on the wager package's **draws mode**
(`GameSchema.draws`; every other sport is unchanged, which `tests/wager/test_outcome_identity.py` pins):

- **Probabilities.** Every model gives `win_prob` (the unconditional probability of a win) and `draw_prob`;
  the loss is what is left. Margin models (Elo, sklearn, GNN, the baselines) fit an ordered probit (the margin's
  spread and a draw cut together, by maximum likelihood on the validation seasons); a transformer that predicts a
  score distribution reads them off it (`Predictor.draw_cut`, `core/evaluation.calibrate`).
- **Market.** `no_vig_probabilities` removes the bookmaker's margin from the three prices (proportional, power or
  Shin; the EPL uses proportional, `experiments/epl/README.md`). The market arm is the closing market average
  (`avg_*`, from 2019-20), the same bookmakers in every season; the games table's preferred bookmaker (closing
  Pinnacle where it has prices) is a second arm, `book`.
- **Cold start.** A club the model has no state for (promoted, or back after years away) is predicted from an empty
  history rather than left out (`Sport.cold_start`; Elo and the transformer). The ingest adds `promoted` /
  `opp_promoted` (not in the previous season's league) and `odds_closing` (the prices are closing prices).
- **Scoring.** The ranked probability score (RPS, lower is better; `core/metrics.three_way_scores`) on every game,
  draws included, with multiclass Brier and log loss beside it. `backtest`, `benchmark`, the ablation tables and
  tuning report RPS with paired 95% CIs against the market. There are no spread or moneyline records: a draw loses a
  side bet (1X2 staking is a later package) and the Asian handicap is out of scope.

```bash
runitback-wager epl download --output_file data/epl/raw.csv   # games + odds: 2000-01 on (--first_season 2001), plus the coming week's fixtures
runitback-wager epl process --games data/epl/raw.csv --output_file data/epl/games.csv
runitback-wager epl backtest --games data/epl/games.csv --family elo   # RPS of the model and the market, last 5 seasons
runitback epl download --start 2020                             # → data/epl/players.parquet; checks every season against the games table
```

**In the app.** The served model is `tf_tot_e4` (`runitback.wager.epl.PRODUCTION`): the transformer with a goals-total head,
a 4-seed ensemble. On 2022-2026 it is not distinguishable from Elo on the ranked probability score and is about
0.009 behind the market's closing price, and its P(over 2.5) is worse than the market's
(`experiments/epl/README.md`); the app shows it beside the market, not as an edge. `runitback.wager.web.sports.epl` is the
view and `Snapshot` has a three-way mode (`GameSchema.draws`): a prediction carries `win_prob`, `draw_prob` and
`away_prob` beside the market's no-vig `market_prob`, `market_draw_prob` and `market_away_prob`; its pick is the outcome
the model rates furthest above the market's; a level game's winner is `draw`; there is no spread pick (the market's
handicap is the Asian one, which the app does not grade: `has_spread` is false) and the challenge offers the
over/under only. The pages show home / draw / away bars, a win/draw/loss row in the market table, and the ranked
probability score on the performance page. *Train predictions* builds it (`build-epl`, no key and no inputs of its
own) and *Refresh predictions* exports it once Train has published it.

**Games** (`src/runitback/wager/epl/data/download.py`) come from [football-data.co.uk](https://www.football-data.co.uk/englandm.php):
one CSV per season, no key. One row per team per game, as in the other sports: `result` is the goal
difference, `location` is +1 / -1 (no neutral sites), seasons are keyed by their ending year (2025-26 is
2026), `game_id` is `<season>_<home>_<away>` and teams are three-letter codes (`runitback.wager.epl.data.teams`;
a newly promoted club raises until it is added there).

| Columns | From |
|---|---|
| `goals`, `half_time_goals`, `shots`, `shots_on_target`, `corners`, `fouls`, `yellow_cards`, `red_cards` (and `opp_*`), `referee` | the file's results block; shots and cards from 2000-01 |
| `moneyline`, `opp_moneyline`, `draw_moneyline` | home / away / draw prices, American odds |
| `total_line` (always 2.5), `over_odds`, `under_odds` | over / under 2.5 goals |
| `spread_line` | the Asian handicap as the team's expected margin (positive: favored) |
| `odds_source` | the bookmaker behind the 1X2 prices |

Each price comes from the first bookmaker with a full set, in this order: closing Pinnacle, closing market
average, closing bet365, the same three before closing prices existed, then William Hill, Interwetten and
Ladbrokes. Totals start in 2002-03 and handicaps in 2005-06. Because of the draw, the two-way
`moneyline` pair is not a win probability: it needs `draw_moneyline` too.

The files are hand-maintained and the parser copes with their history: latin-1 files, two- and four-digit
years, blank trailing rows, and 2003-04 / 2004-05 rows that list extra bookmakers past the header. The
2026-27 file also has per-match expected goals (`HxG`, `AxG`), which earlier seasons lack; they are not
loaded yet. Finished seasons are cached in `data/epl/epl_cache`.

**Players** (`src/runitback/epl/data/players.py`, `runitback epl download`; `RUNITBACK_EPL_DATA` moves `data/epl`) come from the Fantasy Premier League (FPL) data:
finished seasons from the community archive [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League),
the current season from the live FPL API (`fantasy.premierleague.com/api`, about 460 requests), which the
archive trails. One row per player per game played (`minutes > 0`), keyed to the games table's `game_id`.

- The player's team is the fixture's home or away team, not his current club, so transfers are right;
  `player_id` is the FPL `code`, stable across seasons (the FPL `element` id is not).
- Stats: minutes, starts, goals, assists, clean sheets, cards, saves, bonus, BPS, the influence /
  creativity / threat indexes, price and ownership. `starts` and expected goals / assists / goal
  involvements / goals conceded (`xg`, `xa`, `xgi`, `xgc`) exist from 2022-23; before that they are
  empty (missing, not zero).
- It starts in 2019-20: the archive's earlier seasons lack team ids. A postponed and replayed fixture
  appears twice in the FPL data; the row where the player played is kept.
- `check(players, games)` compares every team-game's player goals (plus the opponent's own goals) with the
  score and lists games without player rows. 2019-20 to 2026-27 have no gaps and no mismatches.

Tests: `tests/wager/test_epl.py` and `tests/epl/test_players.py` (offline, synthetic files).
