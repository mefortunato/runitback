# Run It Back

Simulate sports games one play at a time, or replay a matchup a thousand times.

**Try it: [runitback.mfort.dev](https://runitback.mfort.dev)**

Run It Back has two parts:

- **Game simulators.** A transformer reads the game so far and samples what happens next; a
  deterministic rules engine applies it, so every simulated game is legal. Step through a game play
  by play, call plays yourself, watch live win probability, or forecast a matchup over 1,000 games.
- **Predictions.** Game-level models for the spread, moneyline and total of upcoming games, with a
  walk-forward backtest, power rankings and player values. "Model only" below means the model
  exists in `runitback.wager` but isn't on the site yet.

| Sport | Simulator | Predictions | Details |
|---|---|---|---|
| NFL | ✅ (players, lineups, coaches, full seasons) | ✅ | [docs/sports/nfl.md](docs/sports/nfl.md) |
| NBA | ✅ (team level, full seasons) | ✅ | [docs/sports/nba.md](docs/sports/nba.md) |
| College football | ✅ (team level) | ✅ | [docs/sports/cfb.md](docs/sports/cfb.md) |
| MLB | data only | model only | [docs/sports/mlb.md](docs/sports/mlb.md) |
| NHL | rules engine and data | ✅ | [docs/sports/nhl.md](docs/sports/nhl.md) |
| College basketball (men's and women's) | engine and foundation models | ✅ | [docs/sports/college-basketball.md](docs/sports/college-basketball.md) |
| WNBA | engine and foundation models | ✅ | [docs/sports/wnba.md](docs/sports/wnba.md) |
| Premier League | none | ✅ (win / draw / loss and total) | [docs/sports/epl.md](docs/sports/epl.md) |

## Quick start

You need Python 3.10+ and Node 18+. This takes about 5 minutes and needs no data download or
training.

```bash
git clone https://github.com/mefortunato/runitback && cd runitback
python -m venv .venv && . .venv/bin/activate
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e .
(cd web && npm install && npm run build)
runitback nfl fetch-model     # downloads the released NFL model and checks its SHA-256
runitback nba fetch-model     # optional: the released NBA model
runitback serve               # open http://127.0.0.1:8000
```

Or simulate from Python:

```python
from runitback.nfl import Simulator, simulate_games
sim = Simulator.load("runs/nfl/prod/model.pt")
r = simulate_games(sim, home="KC", away="BUF", season=2026, n=1000, seed=0)
print(r.home_win, r.home_score_mean, r.away_score_mean)
```

The same is available over HTTP (`POST /api/nfl/simulate`) and the CLI
(`runitback nfl simulate KC BUF --season 2026 --n 1000`).

## Repository layout

| Path | What's there |
|---|---|
| `src/runitback/core` | Shared transformer blocks, score summaries, scheduler, training helpers |
| `src/runitback/<sport>` | Each sport's vocabulary, rules engine, data pipeline, model and sampler |
| `src/runitback/wager` | Game-level spread / moneyline / total models (`runitback-wager`) |
| `src/runitback/server.py` | One FastAPI server for every sport's API and the web app |
| `web/` | The web app (Vite + React + TypeScript) |
| `experiments/` | Experiment configs and write-ups, per sport |
| `docs/` | Detailed documentation (below) |

## Documentation

- [Training and using the simulators](docs/training.md): data pipeline, training (CPU or GPU),
  Python / HTTP / CLI usage, simulated seasons
- [Predictions data](docs/predictions.md): how the predictions pages are built and refreshed
- [Deployment](docs/deployment.md): publishing models, Cloud Run, GitHub Actions
- [Tests](docs/testing.md): what the test suite covers
- Per sport: [NFL](docs/sports/nfl.md) · [NBA](docs/sports/nba.md) ·
  [College football](docs/sports/cfb.md) · [MLB](docs/sports/mlb.md) · [NHL](docs/sports/nhl.md) ·
  [College basketball](docs/sports/college-basketball.md) · [WNBA](docs/sports/wnba.md) ·
  [Premier League](docs/sports/epl.md)
- [Multi-sport player model plan](docs/multisport/PLAN.md)

## Development

```bash
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[data,dev,wager]"
pytest                                  # or tests/nfl, tests/nba, tests/wager, ...
(cd web && npm ci && npm run build)     # type-checks with tsc -b
(cd web && npm run dev)                 # Vite on :5173, proxies /api to :8000
```

Data comes from [SportsDataverse](https://www.sportsdataverse.org/) (nflverse, hoopR and ESPN
play-by-play), MLB's Stats API and the NHL's APIs.
