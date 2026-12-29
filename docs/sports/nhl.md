# NHL

`runitback.nhl` so far holds the event and personnel data, the projected lineups and the player
values for the player-based wager model (`docs/multisport/PLAN.md`, H1, H3 and H2). There is no
simulator yet.

```bash
runitback nhl download --start 2011 --end 2027   # → data/nhl/raw/: play-by-play, schedule, players, gap shift charts
runitback nhl events --start 2011 --end 2027     # → data/nhl/processed/{events_<season>,games,players}.parquet, prints coverage
runitback nhl lineups [--live]                   # → data/nhl/processed/{played,projected}_lineups.parquet (--live: + projected_lineups_upcoming.parquet), prints the check vs actual
runitback nhl player-values --start 2011 --end 2027  # → data/nhl/processed/{segments,shots}.parquet; player_values/nhl/{pv,pv_actual,fits,goalie_fits}.parquet, usage.json, values_latest.csv
                                                 #   (--upcoming <lineups>: + the upcoming games' rows; --reuse <dir>: refit only the non-final weeks)
```

| Piece | File | What it does |
|---|---|---|
| Download | `src/runitback/nhl/data/download.py` | sportsdataverse `nhl_pbp_full` (each release file checked by its `season` column; the file names are inconsistent), the schedule and player positions (`api.nhle.com/stats/rest`), shift charts for gap games |
| Events | `src/runitback/nhl/data/events.py` | one row per event with the skaters (`home_1..6`, `away_1..6`) and goalies on ice, strength from the home side, `xg`; `CHANGE` rows attributed to games and sides; games with missing personnel rebuilt from the shift charts |
| Lineups | `src/runitback/nhl/data/lineups.py` | each team-game as played (TOI, 5-on-5 lines and pairs, starting goalie) and its projected lineup from the previous game, with two starting-goalie options |
| Player values | `src/runitback/nhl/player_values.py` | shift segments from the events; weekly, leak-free expected-goals adjusted plus-minus per 60 (offense and defense, F / D replacement levels) on the `runitback.core` fitter, plus goalies' goals saved above expected per shot; each team-game's `pv.parquet` row (`experiments/nhl/README.md`) |

**In production** (H6, `experiments/nhl/README.md`): the predictions page's NHL model is `prod_pvc_e4`, the
box-score model plus each group's (F / D offense and defense, the starting goalie) change in projected-lineup
value, 4 seeds. Train predictions (`build-nhl`) and Refresh predictions rebuild the values from the public
sources with `RUNITBACK_NHL_PLAYER_VALUES` set; the upcoming games' lineups are each team's last game with
its starter in net (`lineups --live`). The weekly fits are cached ([the fit cache](../training.md#the-weekly-fit-cache)),
so a rebuild fits only the new or changed weeks. There is no lineup editor or players page for the NHL yet.

Coverage (share of play events with skaters on ice for both teams, after the shift-chart fallback):
99.9–100% in every season from 2010-11. The fallback rebuilds 176 games of 2019-20 (every event but
no personnel in the release) and about 150 partial games elsewhere. Rebuilt from shift charts,
15 complete games per season match the release's personnel on 98.8–100% of events (100% through
2020-21). Gaps that remain: **2014-15 is not in the release** (no events at all), **2009-10 has
no personnel** in either source (events and `xg` only), and 17 games of April 2025 have no
overtime personnel (the NHL API has no shift charts for them).

**Projected lineups** (`runitback nhl lineups`, `runitback.nhl.data.lineups`; work package H3).
`played_lineups.parquet` rebuilds every team-game as played from the events: the skaters who
dressed, their TOI and 5-on-5 TOI, forward lines and defense pairs (grouped greedily by shared
5-on-5 ice time and numbered by TOI), and the starting goalie (in net at the game's first event).
`projected_lineups.parquet` gives each team-game the **previous game's** skaters, lines and TOI.
Nothing from the game itself is used for them. The starting goalie has no history of announced
starters, so the goalie rows carry both options, and `lineup(proj, goalie=...)` picks one:

- **(a) `goalie_prev`**: the previous game's starter. Leak-free.
- **(b) `goalie_actual`**: the actual starter, treated as known at puck drop. **This leaks.**
  Teams confirm starters on game day (morning skate, warm-ups), so a closing line has usually
  priced him in. But a backtest with (b) also knows him in games where the line or the
  prediction was made before the announcement (opening lines, morning refits), and in the rare
  game where the announced starter is scratched in warm-ups. Rows that use it are flagged
  `known_at_drop`. Only the starter's identity comes from the game, not his TOI or any result.

Against the games as played (`evaluate`, by season: 2021-25 is the mean of 2020-21 to 2024-25,
about 2,600 team-games a season; the range covers every complete season):

| | 2021-25 | range 2011-2026 |
|---|---|---|
| dressed skaters projected | 93.6% | 92.7–94.6% |
| all 18 right | 31.5% | 26–35% |
| forwards on the projected line / D on the projected pair | 46.4% / 55.6% | 44–51% / 52–56% |
| TOI error per skater (minutes) | 3.63 | 3.46–3.83 |
| **(a) previous starter starts** | **47.1%** | 66.5% (2013) → 43.5% (2026) |
| (a) on the second night of a back-to-back (15% of team-games) | 11.1% | 45% (2013) → 4.5% (2024) |
| (b) differs from (a): games where the leak adds information | 52.9% | 34–56% |
| leak-free reference rule (`usual_starter`, not a projection mode) | 64.5% | 62–72% |

- **(a) is a weak projection, and getting weaker.** Teams now split starts: since 2020-21 the
  previous starter starts fewer than half the time, and almost never on the second night of a
  back-to-back. So (b) knows the starter in more than half the games where (a) does not.
- **A schedule-aware rule recovers about a third of the gap without leaking.**
  `usual_starter` (the goalie with the most starts in the team's last 10 games; on a back-to-back,
  the most frequent one who did not start the night before) is right in 64.5% of 2021-25
  team-games. It is reported by `evaluate` only. Whether H6 should use it as a third option is
  left to that package.
- **Skaters are stable; lines are not.** About one dressed skater changes per team-game, but
  only about half the forwards stay on the same rebuilt line, so line slots are noisy and
  group-level (F / D) sums are the safer input. A season opener keeps 63% of the dressed
  skaters (47% in 2015-16, whose previous game is in 2013-14, because 2014-15 is missing).
  Seasons are named by the year they end (2025 = 2024-25), as in the events tables.
- **Known gaps.** No injury or roster information: a player hurt in the previous game or traded
  since stays in. There is no live (upcoming-game) projection yet.

## NHL rules engine

The rules engine and vocabulary (work package H4); the generator model and pages come in later
packages. Games are modeled one
**event** at a time. Hockey has no possession to track, so each event belongs to the team that did
it (`side`), or to nobody (a stoppage, the end of a period).

| Piece | File | Notes |
|---|---|---|
| Vocabularies | `src/runitback/nhl/vocab.py` | event types, results, phases, teams, rule constants |
| Rules engine | `src/runitback/nhl/engine/rules.py` | `apply_outcome(state, outcome)`, legality, penalty box, overtime, shootout |
| Replay check | `src/runitback/nhl/engine/replay.py` | sportsdataverse `nhl_pbp_full` rows → engine outcomes, replayed and compared with the data |

**Events** (`play_type` → `result`, plus `side` and `elapsed` seconds): `faceoff` (won) · `shot`
(goal, saved, missed, blocked; credited to the shooting team) · `hit` · `giveaway` · `takeaway` ·
`penalty` (minor, matched_minor, double_minor, major, coincidental, misconduct, penalty_shot;
credited to the penalized team) · `delayed_penalty` · `stoppage` (goalie_freeze, icing, offside,
out_of_play, timeout, other) · `goalie_pull`, `goalie_return` · `period_end` · `shootout` (goal,
saved, missed). Phases: faceoff (play is stopped), live, penalty shot, shootout.

**Engine rules:** play restarts with a faceoff after every stoppage, goal and penalty. Minors
(2:00), double minors (4:00) and majors (5:00) take a skater off; at most two penalties per team are
served at once (a third waits) and a team never has fewer than three skaters. A power-play goal
ends the shortest minor of the team with more penalties being served (a double minor's current
two minutes); majors are served in full. Penalties assessed at one stoppage are labeled by what
they do (rules 19.1 and 19.5): one minor each at full 5-on-5 strength is played 4-on-4
(`matched_minor`, never released by a goal); otherwise equal time cancels (`coincidental`), so a
minor against a double minor leaves a two-minute power play. Two minors to one player are a double
minor. A penalty shot is one attempt by the fouled team, then a faceoff. A pulled goalie adds an
extra attacker until the goalie returns or the period ends. Penalty time carries across periods.
Regular-season overtime is 5 minutes of 3-on-3 (4-on-4 before 2015-16): a penalty gives the
other team an extra skater, and a player leaving the box makes it 4-on-4 until the next stoppage.
Playoff overtime is 20-minute 5-on-5 periods. An overtime goal ends the game. A regular-season
game tied after overtime goes to a shootout (three rounds, then sudden death, decided as soon as
one team cannot catch up; the winner gets one goal). Periods end only on a `period_end` event,
once the clock is under 4 minutes in play (0:00 at a stoppage).

**Engine replay check** (`python -m runitback.nhl.engine.replay 2011 ... 2025`): every real event
is applied to the engine, and the engine's next state is compared with what the data says
independently: the score (goal rows), the period, the skaters on the ice for each team and whether
each net is empty (the shift-based on-ice columns at the next event), and whether the next real
event is legal in the engine's state. The penalty box is never reset from the data. Over
**5.59M transitions in 17,877 games (2010-11 to 2024-25), the engine agrees on 99.72%** (99.65%
before repairing feed gaps). Every season is at or above 99.6%, except 2019-20 (97.93%), where many
games' shift data shows strength changes no penalty explains. Details:

- The on-ice columns have one-second resolution and show the end of a second at stoppages, so they
  are compared at the last event of each second, and a penalty ending in that second may go
  either way. Games with no shift data (174 in 2019-20), or where a goalie is missing from it on
  more than 15% of events, are not compared on the ice (279 games in all); their score, period
  and legality still are.
- Repairs for gaps in the feed (2,545 implied events, mostly before 2019): an implied stoppage
  before a faceoff during play, an implied faceoff before play after a stoppage (credited to the
  team that acts; faceoffs listed up to 2 seconds late are moved instead), and an implied period
  end where one is missing.
- The data lists shootout attempts with each team's goals after its misses; the order is rebuilt
  so the teams alternate and the shootout is decided on the last attempt (where several orders
  fit, the first is used). Penalty-shot calls are listed after the attempt and are moved before it.
- Files: the release's file names don't follow one season convention (`play_by_play_2011` is
  2010-11, `play_by_play_2015` is 2015-16), so the season comes from the `season` column. 2014-15 is
  missing from the release, `play_by_play_2018` and `_2019` are both 2018-19, and 2009-10 has no
  on-ice columns.
