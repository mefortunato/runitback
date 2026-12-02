# Tests

```bash
pytest
```

The suite covers engine rules (scoring, downs, penalties, halftime, PATs after time expires, and
the three OT eras), a replay of real 2024 games through the engine, a check that training-time
legality masks match sampling-time masks, sampler termination, and the API. The NBA tests cover the
engine (and-ones, free-throw trips, quarter possession, OT, timeouts), ratings, a replay of real
games when `data/nba/raw` exists, mask agreement when `data/nba/processed` exists, the sampler,
the NBA API, and the combined server's routes. The MLB tests replay three real Stats API feeds
(`tests/mlb/fixtures`) against the feed's own bases, outs, score and box score, and cover the
client's cache, retries and throttle and the leakage-free run values. The NHL tests cover the
events table, and the engine (power plays and their release, stacked and coincidental penalties,
empty nets, 3-on-3 and playoff overtime, penalty shots, the shootout, and random legal play always
finishing a game), the play-by-play conversion, a replay of four real 2024-25 games
(`tests/nhl/fixtures`), and a full-season replay when `data/nhl/raw` exists. The college football tests
cover the name-to-id mapping, quarterback plays and starters, leak-free weekly quarterback values and
the per-game starting-QB terms, on synthetic data. The WNBA tests (`tests/wnba`) cover the bonus rules (the
quarter and overtime limits, the last two minutes, the resets), quarter possession and overtime, the reader on
synthetic rows (fouls with and without trips, kept balls, offensive fouls, jump balls), a replay of four real
games from 2006 to 2026 (`tests/wnba/fixtures`), a full-season replay when `data/wnba/raw` exists, and a fold
trained end to end.
