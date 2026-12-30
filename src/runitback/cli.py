"""Command-line interface: runitback serve, runitback <nfl|nba> download | preprocess | train |
evaluate | calibrate | simulate | serve, runitback mlb download | process | lineups | player-values |
probables, runitback nhl download | events | lineups, runitback epl download, runitback cfb download | preprocess | train |
foundation | players | player-values, runitback college download | players | lineups | cbbd |
player-values | pbp-download | pbp-preprocess | foundation, and runitback wnba download | preprocess |
foundation | players | lineups | player-values."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import typer

from .cfb import paths as cfb_paths
from .epl import paths as epl_paths
from .nba import paths as nba_paths
from .nhl import paths as nhl_paths
from .nfl.paths import data_dir, default_checkpoint, runs_dir

app = typer.Typer(add_completion=False, help="Run It Back: simulate sports games one play at a time")
nfl = typer.Typer(add_completion=False, help="NFL: data, training, evaluation, simulation and the web app")
nba = typer.Typer(add_completion=False, help="NBA: data, training, evaluation, simulation and the web app")
app.add_typer(nfl, name="nfl")
nhl = typer.Typer(add_completion=False, help="NHL: event and personnel data")
epl = typer.Typer(add_completion=False, help="Premier League: player appearances (Fantasy Premier League data)")
mlb = typer.Typer(add_completion=False, help="MLB: plate-appearance data from MLB's Stats API")
cfb = typer.Typer(add_completion=False, help="College football: play-by-play, the college rules engine and its "
                                              "generator, players and quarterback values")
app.add_typer(nba, name="nba")
app.add_typer(mlb, name="mlb")
app.add_typer(nhl, name="nhl")
app.add_typer(epl, name="epl")
app.add_typer(cfb, name="cfb")
college = typer.Typer(add_completion=False, help="College basketball (cbb / wcbb): player values and rotations")
app.add_typer(college, name="college")
wnba = typer.Typer(add_completion=False, help="WNBA: play-by-play, the WNBA rules engine and its generator folds")
app.add_typer(wnba, name="wnba")
DATA = data_dir()
RUNS = runs_dir()
DEFAULT_CKPT = default_checkpoint()
NBA_DATA = nba_paths.data_dir()
NBA_RUNS = nba_paths.runs_dir()
NBA_CKPT = nba_paths.default_checkpoint()
WNBA_DATA = nba_paths.wnba_data_dir()
NHL_DATA = nhl_paths.data_dir()
EPL_DATA = epl_paths.data_dir()
CFB_DATA = cfb_paths.data_dir()


def _log():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


@nfl.command()
def download(start: int = 1999, end: int = 2026, force: bool = False,
             players: bool = typer.Option(True, help="also download snap counts, participation, players and coaches"),
             refresh_latest: bool = typer.Option(True, help="re-download the last season even if cached "
                                                              "(it may still be in progress)")):
    """Download play-by-play via SportsDataverse, plus player and coach data from nflverse. Cached seasons
    are kept unless --force."""
    from .nfl.data.download import download_season
    _log()
    for s in range(start, end + 1):
        typer.echo(download_season(s, DATA / "raw", force or (refresh_latest and s == end)))
    if players:
        from .nfl.data.players import download_players
        download_players(list(range(start, end + 1)), DATA / "raw", force)


@nfl.command()
def preprocess(start: int = 1999, end: int = 2026):
    """Convert raw play-by-play to engine/model format and report engine replay agreement."""
    from .nfl.data.preprocess import preprocess as run
    _log()
    run(list(range(start, end + 1)), DATA / "raw", DATA / "processed")


@nfl.command()
def train(out: Path = RUNS / "prod",
          data: list[Path] = typer.Option(None, help="games/plays directory; repeat to combine several "
                                                      "(e.g. processed + synthetic). Default: data/nfl/processed"),
          init: Path = typer.Option(None, help="fine-tune: start from this checkpoint's weights and architecture"),
          val_season: int = typer.Option(None, help="hold out late-season games of this season"),
          val_week: int = 10, epochs: int = 10, d_model: int = 192, n_layers: int = 4, n_heads: int = 6,
          batch_size: int = 32, lr: float = 1e-3, threads: int = 0, max_games: int = 0,
          lineups: bool = typer.Option(True, help="player-level depth charts, per-play personnel and coaches"),
          player_dim: int = typer.Option(32, help="player/coach embedding width (0 = d_model)"),
          lineup_dropout: float = 0.2, unk_lineup_prob: float = 0.2, other_player_prob: float = 0.05,
          prev_lineup_prob: float = typer.Option(0.0, help="share of team-games trained on the previous game's "
                                                            "depth chart (what users start from)"),
          box_weight: float = typer.Option(0.0, help="weight of the game-level box-score loss (0 = off)"),
          who: bool = typer.Option(False, help="predict which player gets the ball (player stat lines)"),
          qb_weight: float = typer.Option(0.0, help="weight of the passer target (each pass play's result "
                                                     "and yards from the QB's embedding alone; 0 = off)"),
          carrier_weight: float = typer.Option(0.0, help="weight of the ball-carrier target (the play's result "
                                                          "and yards from the carrier's embedding; needs --who)"),
          players_only: bool = typer.Option(False, help="no team identity (franchise / team-season / season "
                                                         "tokens, ratings, coach records): offense and defense "
                                                         "are pooled from the players and head coaches"),
          player_effects: bool = typer.Option(False, help="add the passer / carrier heads to the play's result "
                                                          "and yards (with --qb-weight / --carrier-weight)"),
          all_effects: bool = typer.Option(False, help="additive per-player effects for all 22 on the field "
                                                       "(every position) in the play's result and yards"),
          lineup_weight: float = typer.Option(0.0, help="weight of the lineup-only target (result and yards "
                                                         "from the 22 players' effects alone; with --all-effects)"),
          min_season: int = typer.Option(1999, help="first season trained on (players-only: 2013, "
                                                     "where depth charts start)"),
          ratings: bool = typer.Option(True, help="pre-game team-strength ratings as inputs (off: team "
                                                   "strength must come from the lineups and history)"),
          unk_ts_prob: float = typer.Option(0.1, help="share of games trained with the team-season "
                                                       "tokens unknown (1 = never use them)"),
          device: str = typer.Option("auto", help="auto (CUDA GPU, then Apple MPS, then CPU), cpu, cuda, cuda:N or mps"),
          amp: bool = typer.Option(True, help="bf16 mixed precision on CUDA GPUs that support it"),
          ):
    """Train the transformer (or fine-tune one with --init)."""
    from .nfl.train import train as run
    _log()
    run(data or [DATA / "processed"], out, val_season=val_season, val_week=val_week, epochs=epochs,
        d_model=d_model, n_layers=n_layers, n_heads=n_heads, batch_size=batch_size, lr=lr,
        threads=threads or None, max_games=max_games or None, init=init, device=device, amp=amp,
        use_lineups=lineups, player_dim=player_dim, lineup_dropout=lineup_dropout, unk_lineup_prob=unk_lineup_prob,
        other_player_prob=other_player_prob, prev_lineup_prob=prev_lineup_prob, box_weight=box_weight, who_head=who,
        use_ratings=ratings, unk_ts_prob=unk_ts_prob, qb_weight=qb_weight,
        carrier_weight=carrier_weight, players_only=players_only, min_season=min_season,
        player_effects=player_effects, all_effects=all_effects, lineup_weight=lineup_weight)


@nfl.command()
def foundation(root: Path = typer.Option(Path("foundation/nfl"), help="fold directory (RUNITBACK_NFL_FOUNDATION)"),
               season: list[int] = typer.Option(None, help="fold (test season); repeat for several. "
                                                           "Default: the backtest's last 5 and the current"),
               train: bool = typer.Option(True, help="train a fold that has no model (about an hour each)"),
               existing: bool = typer.Option(False, help="only add new games to the folds already in --root "
                                                         "(no training; the daily refresh)"),
               data: Path = DATA / "processed", threads: int = 0):
    """Foundation folds for the production wager model: train missing ones, embed new games."""
    _log()
    from .core.foundation import default_seasons, existing_folds
    from .nfl.foundation import NFL, prepare
    if existing:
        season = existing_folds(root)
        train = False
    elif not season:
        season = default_seasons(NFL, data)
    for s, what in prepare(root, data, season, train=train, threads=threads or None).items():
        typer.echo(f"fold{s}: {what}")


@nfl.command("lineup-features")
def lineup_features(ckpt: Path = typer.Option(..., help="the fold's foundation checkpoint"),
                   out: Path = typer.Option(..., help="the fold's embedding directory (has pca_32.npz)"),
                   fold: int = typer.Option(..., help="the fold's test season (projections fit before it)"),
                   sets: list[str] = typer.Option(["lu", "cf"], help="lu (lineup change) and/or cf "
                                                                      "(counterfactual history)"),
                   data: Path = DATA / "processed", raw: Path = DATA / "raw", threads: int = 0):
    """Projected lineups and the wager model's lineup context (runitback.nfl.lineup_features)."""
    import torch
    _log()
    if threads:
        torch.set_num_threads(threads)
    from .nfl.lineup_features import lineup_table
    typer.echo(lineup_table(ckpt, data, raw, fold, out, tuple(sets)))


@nfl.command("player-values")
def player_values(out: Path = typer.Option(Path("player_values/nfl"), help="output directory "
                                                                           "(RUNITBACK_NFL_PLAYER_VALUES)"),
                  first_season: int = 2016, jobs: int = 0,
                  download: bool = typer.Option(True, help="refresh the current season's depth charts, "
                                                           "injury reports and rosters first"),
                  data: Path = DATA / "processed", raw: Path = DATA / "raw"):
    """Weekly player values and each game's lineup values for the production wager model (pbp32_pvc):
    pv.parquet, plus the lineup editor's lineups.parquet / slots.json (runitback.nfl.player_values)."""
    import os

    import pandas as pd

    from .nfl import player_values as pv
    _log()
    gv = pv.game_table(data, raw, first_season, jobs or os.cpu_count() or 1, download=download)
    pv.write_game_table(gv, out, pd.read_parquet(data / "players.parquet"))
    typer.echo(f"{len(gv.pv)} team-games, {gv.lineups.game_id.nunique()} upcoming games -> {out} "
               f"(latest fit: before {gv.latest.before})")


@nfl.command()
def embed(ckpt: Path = typer.Option(..., help="foundation (play-by-play) checkpoint"),
          out: Path = typer.Option(..., help="output directory"),
          before_season: int = typer.Option(..., help="fit the projection on games before this season "
                                                      "(the walk-forward fold's test season)"),
          dim: list[int] = typer.Option([32], help="projection widths; repeat for several"),
          data: Path = DATA / "processed"):
    """Per-team-game embeddings from the play-by-play model, for the wager models (runitback.wager)."""
    _log()
    from .nfl.embed import embed_fold
    for d in dim:
        typer.echo(embed_fold(ckpt, data, out, before_season, d))


@nfl.command()
def evaluate(ckpt: Path = RUNS / "eval" / "model.pt", sims: int = 200, out: Path = RUNS / "eval" / "report.json",
             strength_scale: float = typer.Option(None, help="override the checkpoint's calibrated scale")):
    """Next-play metrics vs baseline and full-game simulation metrics on the held-out games."""
    from .nfl.evaluate import run
    _log()
    report = run(ckpt, DATA / "processed", sims_per_game=sims, raw_dir=DATA / "raw", strength_scale=strength_scale)
    out.write_text(json.dumps(report, indent=1))
    typer.echo(json.dumps(report, indent=1))


@nfl.command()
def calibrate(ckpt: Path = RUNS / "eval_v2" / "model.pt", season: int = 2024, games: int = 100, sims: int = 100,
              write: bool = typer.Option(False, help="store the best scale in the checkpoint")):
    """Fit the team-strength scale (stretches rating gaps) by Brier score on one season."""
    from .nfl.evaluate import calibrate as run
    _log()
    typer.echo(json.dumps(run(ckpt, DATA / "processed", season, games, sims, write=write), indent=1))


@nfl.command()
def simulate(home: str, away: str, season: int = 2026, n: int = 1000, game_type: str = "REG",
             seed: int = None, ckpt: Path = DEFAULT_CKPT, out: Path = None, scores: bool = False):
    """Sample N full games and print / save the outcome distribution (.json or .csv)."""
    from .nfl.sim.api import simulate_games
    from .nfl.sim.sampler import Simulator
    sim = Simulator.load(ckpt)
    res = simulate_games(sim, home.upper(), away.upper(), season, n=n, game_type=game_type, seed=seed)
    _write_result(res, out, scores)


@nfl.command("refresh-lineups")
def refresh_lineups(ckpt: Path = DEFAULT_CKPT,
                    out: Path = typer.Option(None, help="where to write the refreshed checkpoint (default: overwrite --ckpt)"),
                    start: int = typer.Option(1999, help="first season (ratings, career and coach records need history)"),
                    end: int = typer.Option(None, help="last season (default: the current NFL season)"),
                    download: bool = typer.Option(True, help="download the latest nflverse data first")):
    """Update a checkpoint's ratings, default depth charts, player usage and coach records from the latest
    data, without retraining. Prints the new file's SHA-256 for publishing a release."""
    import datetime as dt

    from .nfl.refresh import refresh_checkpoint
    _log()
    today = dt.date.today()
    end = end or (today.year if today.month >= 9 else today.year - 1)  # seasons are named by their start year
    summary = refresh_checkpoint(ckpt, out or ckpt, DATA / "raw", DATA / "processed", start, end, download)
    typer.echo(json.dumps(summary, indent=1))


@nfl.command("register-release")
def register_release(version: str = typer.Argument(..., help="new version, e.g. v0.2.0 (also the release tag)"),
                     ckpt: Path = typer.Option(..., help="the checkpoint attached to that release"),
                     file: Path = typer.Option(None, help="releases.json to edit (default: the installed package's; "
                                                          "pass src/runitback/nfl/releases.json in a checkout)")):
    """Add a published checkpoint to nfl/releases.json and make it the latest (what the Docker image bakes in)."""
    from .nfl.release import RELEASES_FILE
    from .nfl.release import register_release as run
    path = file or RELEASES_FILE
    rel = run(version, ckpt, path)
    typer.echo(json.dumps({"latest": rel["latest"], "file": str(path), **rel["models"][version]}, indent=1))


@nfl.command("next-version")
def next_version(after: str = typer.Option(None, help="version to bump (default: the latest in --file)"),
                 file: Path = typer.Option(None, help="releases.json to read (default: the installed package's)")):
    """Print the next patch version after the latest release (for weekly refreshes)."""
    from .nfl.release import RELEASES_FILE, load_releases, next_patch_version
    typer.echo(next_patch_version(after or load_releases(file or RELEASES_FILE)["latest"]))


@nfl.command("fetch-model")
def fetch_model(version: str = typer.Option(None, help="release version (default: the latest in nfl/releases.json)"),
                dest: Path = DEFAULT_CKPT, force: bool = False):
    """Download a released, pre-trained model (no data download or training needed)."""
    from .nfl.release import fetch_model as run
    typer.echo(f"model ready: {run(dest, version, force)}")


def _serve(host: str, port: int, nfl_ckpt: Path | None = None, nba_ckpt: Path | None = None) -> None:
    import os

    import uvicorn
    if nfl_ckpt is not None:
        os.environ["RUNITBACK_NFL_CKPT"] = str(nfl_ckpt)
    if nba_ckpt is not None:
        os.environ["RUNITBACK_NBA_CKPT"] = str(nba_ckpt)
    uvicorn.run("runitback.server:app", host=host, port=port)


@app.command("serve")
def serve_all(nfl_ckpt: Path = DEFAULT_CKPT, nba_ckpt: Path = NBA_CKPT, host: str = "127.0.0.1", port: int = 8000):
    """Run the API + web app for every sport (a sport without a checkpoint shows how to get one)."""
    _serve(host, port, nfl_ckpt, nba_ckpt)


@nfl.command()
def serve(ckpt: Path = DEFAULT_CKPT, host: str = "127.0.0.1", port: int = 8000):
    """Run the API + web app (NFL checkpoint from --ckpt; NBA from RUNITBACK_NBA_CKPT)."""
    _serve(host, port, nfl_ckpt=ckpt)


# ---------------------------------------------------------------- NBA

@nba.command("download")
def nba_download(start: int = typer.Option(2015, help="first season (the year it ends: 2015 = 2014-15)"),
                 end: int = 2027, force: bool = False,
                 players: bool = typer.Option(True, help="also download the ESPN player box scores")):
    """Download ESPN play-by-play (and player box scores) via SportsDataverse."""
    from .nba.data.download import download_season
    _log()
    for s in range(start, end + 1):
        typer.echo(download_season(s, NBA_DATA / "raw", force))
        if players:
            from .nba.data.players import download_box
            typer.echo(download_box(s, NBA_DATA / "raw", force))


@nba.command("players")
def nba_players(start: int = 2015, end: int = 2027):
    """On-court fives for every event, plus player_games and players tables (data/nba/processed)."""
    from .nba.data.players import build_players
    _log()
    summary = build_players(list(range(start, end + 1)), NBA_DATA / "raw", NBA_DATA / "processed")
    typer.echo(json.dumps(summary, indent=1))


@nba.command("lineups")
def nba_lineups(roster: bool = typer.Option(True, help="candidates are the game's box-score roster (else the "
                                                         "team's last 5 games' rotation, injury DNPs removed only)"),
                live: bool = typer.Option(False, help="also project ESPN's upcoming games (rosters, /injuries, "
                                                      "posted starters)")):
    """Projected pre-game lineups (minutes, starters, ruled out) for every game in player_games.parquet:
    data/nba/processed/projected_lineups.parquet (runitback.nba.data.lineups); prints the check vs actual."""
    from .nba.data.lineups import build_lineups
    _log()
    typer.echo(json.dumps(build_lineups(NBA_DATA / "processed", roster=roster, live=live), indent=1))


@nba.command("player-values")
def nba_player_values(out: Path = typer.Option(Path("player_values/nba"), help="output directory"),
                      start: int = typer.Option(2015, help="first season of possessions"), end: int = 2027,
                      first_season: int = typer.Option(2016, help="first season with pv.parquet rows"),
                      jobs: int = 0, rebuild: bool = typer.Option(False, help="rebuild possessions.parquet"),
                      lineups: Path = typer.Option(None, help="projected lineups to sum (`runitback nba lineups`' "
                                                   "projected_lineups.parquet); default the previous game's rotation"),
                      upcoming: Path = typer.Option(None, help="projected lineups of the upcoming games (`runitback "
                                                    "nba lineups --live`' projected_lineups_upcoming.parquet): their "
                                                    "pv.parquet rows and the lineup editor's lineups.parquet")):
    """Weekly possession-level adjusted plus-minus and each team-game's lineup values (pv.parquet,
    slots.json, values_latest.csv; runitback.nba.player_values). Needs `runitback nba players` first
    (and `runitback nba lineups` for --lineups, `--live` for --upcoming)."""
    import os

    import pandas as pd

    from .nba import player_values as pv
    _log()
    proc, raw = NBA_DATA / "processed", NBA_DATA / "raw"
    seasons = list(range(start, end + 1))
    path = proc / "possessions.parquet"
    poss = pv.build_possessions(seasons, raw, proc) if rebuild or not path.exists() else pd.read_parquet(path)
    poss = poss[poss.season.isin(seasons)]
    poss, pg = pv.franchise_only(poss, pd.read_parquet(proc / "player_games.parquet"))
    players = pd.read_parquet(proc / "players.parquet")
    proj = pv.projected_rotation(pd.read_parquet(lineups)) if lineups else None
    up = pd.read_parquet(upcoming) if upcoming and upcoming.exists() else None
    gv = pv.game_table(poss, pg, players, first_season, jobs or os.cpu_count() or 1, lineups=proj, upcoming=up)
    gv.pv = pv.to_wager_teams(gv.pv, raw, seasons)
    if gv.lineups is not None:
        gv.lineups = pv.to_wager_teams(gv.lineups, raw, seasons)
    pv.write_game_table(gv, out, players)
    n_up = 0 if gv.lineups is None else gv.lineups.game_id.nunique()
    typer.echo(f"{len(gv.pv)} team-games ({n_up} upcoming games), {len(gv.fits)} weekly fits -> {out}")


@nba.command("preprocess")
def nba_preprocess(start: int = 2015, end: int = 2027):
    """Convert raw play-by-play to engine/model events and report engine replay agreement."""
    from .nba.data.preprocess import preprocess as run
    _log()
    run(list(range(start, end + 1)), NBA_DATA / "raw", NBA_DATA / "processed")


@nba.command("train")
def nba_train(out: Path = NBA_RUNS / "prod",
              data: list[Path] = typer.Option(None, help="games/plays directory; repeat to combine several. "
                                                          "Default: data/nba/processed"),
              init: Path = typer.Option(None, help="fine-tune: start from this checkpoint"),
              val_season: int = typer.Option(None, help="hold out the end of this season"),
              val_fraction: float = 0.4, epochs: int = 6, d_model: int = 192, n_layers: int = 4,
              n_heads: int = 6, batch_size: int = 32, lr: float = 1e-3, threads: int = 0, max_games: int = 0,
              min_season: int = 2002,
              device: str = typer.Option("auto", help="auto (CUDA GPU, then Apple MPS, then CPU), cpu, cuda, cuda:N or mps"),
              amp: bool = typer.Option(True, help="bf16 mixed precision on CUDA GPUs that support it"),
              ):
    """Train the NBA event transformer (or fine-tune one with --init)."""
    from .nba.train import train as run
    _log()
    run(data or [NBA_DATA / "processed"], out, val_season=val_season, val_fraction=val_fraction, epochs=epochs,
        d_model=d_model, n_layers=n_layers, n_heads=n_heads, batch_size=batch_size, lr=lr,
        threads=threads or None, max_games=max_games or None, init=init, min_season=min_season, device=device, amp=amp)


@nba.command("foundation")
def nba_foundation(root: Path = typer.Option(Path("foundation/nba"), help="fold directory"),
                   season: list[int] = typer.Option(None, help="fold (test season, the year it ends); repeat "
                                                               "for several. Default: the last 5 complete and the current"),
                   train: bool = typer.Option(True, help="train a fold that has no model"),
                   existing: bool = typer.Option(False, help="only add new games to the folds already in --root "
                                                             "(no training)"),
                   epochs: int = typer.Option(0, help="override the fold recipe's epochs (0 = runitback.nba.foundation.TRAIN)"),
                   data: Path = NBA_DATA / "processed", threads: int = 0):
    """Foundation folds (pbp32) for the NBA wager model: train missing ones, embed new games."""
    _log()
    from .core.foundation import default_seasons, existing_folds
    from .nba.foundation import NBA, NBAGenerator, prepare
    gen = NBAGenerator(epochs=epochs) if epochs else NBA
    if existing:
        season = existing_folds(root)
        train = False
    elif not season:
        season = default_seasons(gen, data)
    for s, what in prepare(root, data, season, train=train, threads=threads or None, gen=gen).items():
        typer.echo(f"fold{s}: {what}")


@nba.command("embed")
def nba_embed(ckpt: Path = typer.Option(..., help="the fold's event-model checkpoint"),
              out: Path = typer.Option(..., help="output directory"),
              before_season: int = typer.Option(..., help="fit the projection on games before this season "
                                                          "(the fold's test season)"),
              dim: list[int] = typer.Option([32], help="projection widths; repeat for several"),
              data: Path = NBA_DATA / "processed", threads: int = 0):
    """Per-team-game embeddings (pooled per possession) from the NBA event model, for the wager models."""
    import torch
    _log()
    if threads:
        torch.set_num_threads(threads)
    from .nba.embed import embed_fold
    for d in dim:
        typer.echo(embed_fold(ckpt, data, out, before_season, d))


@nba.command("evaluate")
def nba_evaluate(ckpt: Path = NBA_RUNS / "eval" / "model.pt", sims: int = 100, games: int = 150,
                 out: Path = NBA_RUNS / "eval" / "report.json",
                 strength_scale: float = typer.Option(None, help="override the checkpoint's calibrated scale")):
    """Next-event NLL and full-game simulation metrics (vs Elo and the spread) on held-out games."""
    from .nba.evaluate import run
    _log()
    report = run(ckpt, NBA_DATA / "processed", sims_per_game=sims, max_games=games, strength_scale=strength_scale)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    typer.echo(json.dumps(report, indent=1))


@nba.command("calibrate")
def nba_calibrate(ckpt: Path = NBA_RUNS / "eval" / "model.pt", season: int = 2025, games: int = 100,
                  sims: int = 100, write: bool = typer.Option(False, help="store the best scale in the checkpoint")):
    """Fit the team-strength scale (stretches rating gaps) by Brier score on one season."""
    from .nba.evaluate import calibrate as run
    _log()
    typer.echo(json.dumps(run(ckpt, NBA_DATA / "processed", season, games, sims, write=write), indent=1))


@nba.command("simulate")
def nba_simulate(home: str, away: str, season: int = 2027, n: int = 1000, game_type: str = "REG",
                 seed: int = None, ckpt: Path = NBA_CKPT, out: Path = None, scores: bool = False):
    """Sample N full games and print / save the outcome distribution (.json or .csv)."""
    from .nba.sim.api import simulate_games
    from .nba.sim.sampler import Simulator
    from .nba.vocab import canon_team
    sim = Simulator.load(ckpt)
    res = simulate_games(sim, canon_team(home.upper()), canon_team(away.upper()), season, n=n,
                         game_type=game_type, seed=seed)
    _write_result(res, out, scores)


@nba.command("season")
def nba_season(season: int = 2027, seed: int = 0, temperature: float = 1.0,
               strength: str = typer.Option("checkpoint", help="checkpoint | neutral | randomized"),
               ckpt: Path = NBA_CKPT, out: Path = typer.Option(None, help="save the full result as .json")):
    """Simulate a full season: 82-game schedule, play-in and best-of-seven playoffs."""
    from .nba.sim.sampler import Simulator
    from .nba.sim.season import simulate_season
    sim = Simulator.load(ckpt)

    def progress(stage: str, completed: int, total: int) -> None:
        typer.echo(f"\r{stage}: {completed}/{total} games", nl=False, err=True)

    res = simulate_season(sim, season, seed=seed, temperature=temperature, strength_mode=strength,
                          progress=progress)
    typer.echo("", err=True)
    for conference, table in res["standings"].items():
        typer.echo(f"\n{conference}")
        for row in table["seeds"]:
            typer.echo(f"{row['seed']:>3} {row['team']:<4} {row['wins']:>2}-{row['losses']:<2} {row['status']}")
    for rnd in res["play_in_rounds"]:
        typer.echo(f"\n{rnd['round']}")
        for g in rnd["games"]:
            typer.echo(f"  {g['round']}: {g['away']} {g['away_score']} @ {g['home']} {g['home_score']}")
    for rnd in res["playoffs"]:
        typer.echo(f"\n{rnd['round']}")
        for s in rnd["series"]:
            typer.echo(f"  ({s['high']['seed']}) {s['high']['team']} vs ({s['low']['seed']}) {s['low']['team']}: "
                       f"{s['summary']}")
    typer.echo(f"\nChampion: {res['champion']}")
    if out:
        out.write_text(json.dumps(res, indent=1))
        typer.echo(f"saved {out}")


@nba.command("fetch-model")
def nba_fetch_model(version: str = typer.Option(None, help="release version (default: the latest)"),
                    dest: Path = NBA_CKPT, force: bool = False,
                    optional: bool = typer.Option(False, help="succeed without downloading if no NBA "
                                                              "model has been released yet")):
    """Download a released, pre-trained NBA model (no data download or training needed)."""
    from .nba import release
    if optional and version is None and release.LATEST is None:
        typer.echo("no NBA model released yet; skipping")
        return
    typer.echo(f"model ready: {release.fetch_model(dest, version, force)}")


@nba.command("sha256")
def nba_sha256(ckpt: Path = NBA_RUNS / "prod" / "model.pt"):
    """Print a checkpoint's SHA-256, for adding a release to runitback/nba/release.py."""
    from .core.release import sha256
    typer.echo(f"{sha256(ckpt)}  {ckpt}")


@nba.command("serve")
def nba_serve(ckpt: Path = NBA_CKPT, host: str = "127.0.0.1", port: int = 8000):
    """Run the API + web app (NBA checkpoint from --ckpt; NFL from RUNITBACK_NFL_CKPT)."""
    _serve(host, port, nba_ckpt=ckpt)


# ---------------------------------------------------------------- EPL

@epl.command("download")
def epl_download(start: int = typer.Option(2020, help="first season (the year it ends: 2020 = 2019-20, the first "
                                                      "with team ids in the archive)"),
                 end: int = typer.Option(0, help="last season (0 = the current one, from the live FPL API)"),
                 check: bool = typer.Option(True, help="check every season against the games table "
                                                       "(runitback.wager.epl, downloaded into the same data dir)")):
    """Download every season's player appearances (Fantasy Premier League: the vaastav archive for finished
    seasons, the live API for the current one) into data/epl/players.parquet."""
    from .epl.data.players import download
    from .wager.epl.data.download import download as download_games
    _log()
    games = download_games(cache_dir=str(EPL_DATA / "epl_cache")) if check else None
    players = download(first_season=start, last_season=end or None, cache_dir=str(EPL_DATA / "fpl_cache"),
                       games=games)
    out = EPL_DATA / "players.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    players.to_parquet(out, index=False)
    typer.echo(f"{len(players)} appearances, seasons {players.season.min()}-{players.season.max()} -> {out}")


@epl.command("player-values")
def epl_player_values(players: Path = typer.Option(None, help="the appearances table (default: "
                                                              "data/epl/players.parquet, from `epl download`)"),
                      out: Path = typer.Option(Path("player_values/epl"), help="output directory")):
    """Player values and lineups for the wager model: pv.parquet (each game's lineup projected from the
    team's previous game, leak-free) and pv_actual.parquet (the actual lineup, known at team-sheet time:
    a documented leak), plus levels.parquet (runitback.epl.player_values)."""
    import pandas as pd

    from .epl import player_values as pv
    _log()
    table = pd.read_parquet(players or EPL_DATA / "players.parquet")
    report = pv.write(pv.build(table), out)
    typer.echo(f"{report['rows']} of {report['team_games']} team-games -> {out}")
    typer.echo("projected vs actual lineup level, by group: " + ", ".join(
        f"{g} r={report[f'{g}_corr']:.2f}" for g in pv.GROUPS))


# ---------------------------------------------------------------- NHL

@nhl.command("download")
def nhl_download(start: int = typer.Option(2011, help="first season (the year it ends: 2011 = 2010-11, the "
                                                      "first with personnel)"),
                 end: int = 2027, force: bool = False,
                 refresh_latest: bool = typer.Option(True, help="re-download the last season even if cached "
                                                                "(it may still be in progress)"),
                 shifts: bool = typer.Option(True, help="fetch the shift charts of games whose personnel is "
                                                        "missing from the release"),
                 validate_games: int = typer.Option(0, help="also fetch this many complete games' shift charts "
                                                            "per season, to check the rebuild (`events`)")):
    """Download the nhl_pbp_full play-by-play (sportsdataverse), the schedule and players (NHL stats API),
    and shift charts for the gaps, into data/nhl/raw."""
    from .nhl.data.download import download_players, download_schedule, download_season, download_shifts
    from .nhl.data.events import shift_games
    _log()
    raw = NHL_DATA / "raw"
    seasons = list(range(start, end + 1))
    for s in seasons:
        latest = force or (refresh_latest and s == end)
        typer.echo(f"{s}: {download_season(s, raw, latest)}")
        download_schedule(s, raw, latest)
        download_players(s, raw, latest)
    if shifts:
        for s, games in shift_games(seasons, raw, validate_games).items():
            typer.echo(f"{s}: shift charts for {len(games)} games, {download_shifts(games, raw, force)} fetched")


@nhl.command("events")
def nhl_events(start: int = 2011, end: int = 2027,
               validate_games: int = typer.Option(0, help="rebuild this many complete games per season from "
                                                          "their shift charts and report the agreement")):
    """Events table with the skaters and goalies on ice (data/nhl/processed/events_<season>.parquet), plus
    games.parquet and players.parquet. Prints a per-season coverage summary."""
    from .nhl.data.events import build_events
    _log()
    summary = build_events(range(start, end + 1), NHL_DATA / "raw", NHL_DATA / "processed", validate_games)
    typer.echo(json.dumps(summary, indent=1, default=str))


@nhl.command("lineups")
def nhl_lineups(start: int = typer.Option(0, help="first season (0 = every events_<season>.parquet)"),
                end: int = 2027,
                live: bool = typer.Option(False, help="also project the schedule's upcoming games from each "
                                                      "team's last game: projected_lineups_upcoming.parquet"),
                today: str = typer.Option(None, help="--live: the first date (YYYY-MM-DD; default today, US "
                                                     "Eastern)"),
                days: int = typer.Option(2, help="--live: today and the next DAYS - 1 days")):
    """Each game's projected lines and goalie from the team's previous game
    (data/nhl/processed/projected_lineups.parquet, plus played_lineups.parquet). Goalie rows carry
    both (a) the previous starter (`goalie_prev`) and (b) the actual starter, known at puck drop
    (`goalie_actual`). Prints the check against the games as played. With --live, also the upcoming
    games (the schedule from `runitback nhl download`, which re-downloads the latest season's)."""
    from .nhl.data.lineups import build_lineups
    _log()
    seasons = range(start, end + 1) if start else None
    typer.echo(json.dumps(build_lineups(NHL_DATA / "processed", seasons, live=live, today=today, days=days),
                          indent=1, default=str))


@nhl.command("player-values")
def nhl_player_values(out: Path = typer.Option(Path("player_values/nhl"), help="output directory"),
                      start: int = typer.Option(2011, help="first season of segments"), end: int = 2027,
                      first_season: int = typer.Option(2013, help="first season with pv.parquet rows"),
                      jobs: int = 0, rebuild: bool = typer.Option(False, help="rebuild segments.parquet and "
                                                                               "shots.parquet"),
                      upcoming: Path = typer.Option(None, help="projected lineups of the upcoming games (`runitback "
                                                    "nhl lineups --live`'s projected_lineups_upcoming.parquet): "
                                                    "their rows are added to pv.parquet"),
                      reuse: Path = typer.Option(None, help="an earlier output directory: its final weekly fits "
                                                 "(fits.parquet, goalie_fits.parquet) are reused and only the "
                                                 "other weeks fit. Same settings and seasons only"),
                      solver: str = typer.Option("stopped", help="the ridge's solver: stopped (production: normal "
                                                 "equations summed week by week, stopped early), lsqr (a fit per week, "
                                                 "hours) or exact"),
                      lam: float = typer.Option(0.0, help="ridge penalty (0: the production one)")):
    """Weekly expected-goals adjusted plus-minus per shift segment, goalies' goals saved above expected,
    and each team-game's lineup values from H3's projected lineups (pv.parquet with the previous
    starter, pv_actual.parquet with the actual one; fits.parquet, goalie_fits.parquet, usage.json,
    values_latest.csv; runitback.nhl.player_values). Needs `runitback nhl events` and `lineups` first."""
    if solver not in ("lsqr", "exact", "stopped"):
        raise typer.BadParameter("--solver is lsqr, exact or stopped")
    # a release built by lsqr may be reused with stopped: their values differ by a median 0.0006 per 60
    if (solver == "exact" or lam) and reuse:
        raise typer.BadParameter("--reuse holds production fits: not with --solver exact or --lam")
    import os

    import pandas as pd

    from .nhl import player_values as pv
    _log()
    proc = NHL_DATA / "processed"
    seasons = list(range(start, end + 1))
    paths = proc / "segments.parquet", proc / "shots.parquet"
    if rebuild or not all(p.exists() for p in paths):
        seg, shots = pv.build_segments(seasons, proc)
    else:
        seg, shots = (pd.read_parquet(p) for p in paths)
    seg, shots = seg[seg.season.isin(seasons)], shots[shots.season.isin(seasons)]
    players = pd.read_parquet(proc / "players.parquet")
    games = pd.read_parquet(proc / "games.parquet")
    proj_path = proc / "projected_lineups.parquet"
    proj = pd.read_parquet(proj_path) if proj_path.exists() else None
    if proj is None:
        typer.echo(f"{proj_path} missing (`runitback nhl lineups`): previous-game lineups rebuilt from the segments")
    lineups = pv.from_projected(proj, "prev") if proj is not None else None
    up = pd.read_parquet(upcoming) if upcoming and upcoming.exists() else None
    prior = None
    if reuse and (reuse / "fits.parquet").exists() and (reuse / "goalie_fits.parquet").exists():
        prior = tuple(pd.read_parquet(reuse / f) for f in ("fits.parquet", "goalie_fits.parquet"))
        if not all("final" in d for d in prior):
            typer.echo(f"{reuse}: fits without the `final` column (an older build): not reused")
            prior = None
    gv = pv.game_table(seg, shots, games, players, first_season, jobs or os.cpu_count() or 1, lineups=lineups,
                       upcoming=up, reuse=prior, solver=solver, cfg=pv.apm_config(lam=lam) if lam else None)
    gv.pv = pv.to_wager_teams(gv.pv)
    pv.write_game_table(gv, out, players)
    if proj is not None:   # (b) the actual starter, known at puck drop (H3's documented leak)
        act = pv.game_table(seg, shots, games, players, first_season, lineups=pv.from_projected(proj, "actual"),
                            fitted=gv)
        pv.to_wager_teams(act.pv).to_parquet(out / "pv_actual.parquet", index=False)
    typer.echo(f"{len(gv.pv)} team-games ({gv.upcoming} upcoming), {len(gv.fits)} weekly fits -> {out}")


def _write_result(res, out: Path | None, scores: bool) -> None:
    if out and out.suffix == ".csv":
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["game", "home", "away", "home_score", "away_score"])
            for i, (h, a) in enumerate(res.scores):
                w.writerow([i, res.home, res.away, h, a])
        typer.echo(f"wrote {len(res.scores)} games to {out}")
    d = res.to_dict(include_scores=scores)
    if out and out.suffix != ".csv":
        out.write_text(json.dumps(d, indent=1))
    typer.echo(json.dumps({k: v for k, v in d.items() if k != "margin_hist"}, indent=1))

# ---------------------------------------------------------------- MLB

def _mlb_log():
    _log()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per feed request otherwise


@mlb.command("download")
def mlb_download(start: int = typer.Option(2015, help="first season"), end: int = 2026,
                 workers: int = typer.Option(4, help="download threads (they share one throttle)"),
                 min_interval: float = typer.Option(0.1, help="seconds between requests, all threads")):
    """Cache every finished game's Stats API live feed (data/mlb/raw/feeds; cached games are not
    requested again)."""
    from .mlb import paths as mlb_paths
    from .mlb.data import statsapi
    from .mlb.data.ingest import download
    _mlb_log()
    client = statsapi.Client(min_interval=min_interval)
    typer.echo(json.dumps(download(list(range(start, end + 1)), mlb_paths.feeds_dir(), client, workers)))


@mlb.command("process")
def mlb_process(start: int = typer.Option(2015, help="first season (its run values need the season "
                                                     "before it, so start one season early)"),
                end: int = 2026, workers: int = 4, min_interval: float = 0.1,
                lookback: int = typer.Option(1, help="seasons of run expectancy behind each season")):
    """Plate-appearance, games, lineups, substitutions and players tables per season
    (data/mlb/processed), downloading any feed not cached yet."""
    from .mlb import paths as mlb_paths
    from .mlb.data import statsapi
    from .mlb.data.ingest import build_seasons
    _mlb_log()
    client = statsapi.Client(min_interval=min_interval)
    summary = build_seasons(list(range(start, end + 1)), mlb_paths.feeds_dir(), mlb_paths.processed_dir(),
                            client, workers, lookback)
    typer.echo(json.dumps(summary, indent=1))


@mlb.command("lineups")
def mlb_lineups(sp: str = typer.Option("probable", help="starting pitcher: probable (the feed's, leaks a "
                                                         "late scratch) or rotation (5 team-games ago)"),
                season: list[int] = typer.Option(None, help="seasons to project (default: all processed; "
                                                             "earlier ones are still read as history)"),
                live: list[str] = typer.Option(None, help="also project these dates' upcoming games "
                                                          "(YYYY-MM-DD) from the probables and posted lineups")):
    """Projected lineups (probable starter, previous lineup vs his hand) and the posted stand-in for
    every processed game: data/mlb/processed/{projected,posted}_lineups.parquet
    (runitback.mlb.data.lineups); prints the check vs actual."""
    from .mlb import paths as mlb_paths
    from .mlb.data.lineups import build_lineups
    _mlb_log()
    typer.echo(json.dumps(build_lineups(mlb_paths.processed_dir(), seasons=season or None, sp=sp,
                                        live_dates=live or None), indent=1))


@mlb.command("player-values")
def mlb_player_values(out: Path = typer.Option(Path("player_values/mlb"), help="output directory"),
                      start: int = typer.Option(2015, help="first season of plate appearances"), end: int = 2026,
                      first_season: int = typer.Option(2016, help="first season with pv.parquet rows"),
                      jobs: int = 0, fielding: bool = typer.Option(False, help="also fit fielders 2-9"),
                      lineups: str = typer.Option("projected", help="projected (M3: probable SP, previous "
                                                  "lineup vs his hand), posted (M3: the actual nine) or "
                                                  "previous (the previous game's nine, the actual SP)")):
    """Weekly plate-appearance adjusted plus-minus on RE24 run value and each team-game's lineup values
    (pv.parquet, usage.json, values_latest.csv; runitback.mlb.player_values). Needs `runitback mlb
    process` (and `runitback mlb lineups` for M3's lineups) first."""
    import os

    from .mlb import paths as mlb_paths
    from .mlb import player_values as pv
    from .mlb.data import statsapi
    from .wager.mlb.data.download import team_keys
    _mlb_log()
    tb = pv.load(mlb_paths.processed_dir(), list(range(start, end + 1)))
    proj = None if lineups == "previous" else pv.m3_lineups(mlb_paths.processed_dir(), lineups)
    gv = pv.game_table(tb, first_season, jobs or os.cpu_count() or 1, lineups=proj,
                       cfg=pv.apm_config(fielding=fielding))
    keys = team_keys(statsapi.default_client().get("/v1/teams", sportId=1)["teams"])
    gv.pv = pv.to_wager_keys(gv.pv, keys)
    pv.write_game_table(gv, out, tb.players)
    n_up = 0 if gv.lineups is None else gv.lineups.game_id.nunique()
    typer.echo(f"{len(gv.pv)} team-games ({n_up} upcoming games), {len(gv.fits)} weekly fits -> {out}")


@mlb.command("probables")
def mlb_probables(date: str = typer.Argument(..., help="YYYY-MM-DD")):
    """Announced probable pitchers and posted batting orders for a date's games, as listed now."""
    from .mlb.data.statsapi import probables
    for row in probables(date):
        typer.echo(json.dumps(row))


# ---------------------------------------------------------------- college football

def _cfb_data() -> Path:
    from .cfb import paths as cfb_paths
    return cfb_paths.data_dir()


@cfb.command("download")
def cfb_download(start: int = typer.Option(2004, help="first season (the year it starts; espn_cfb_pbp starts in "
                                                      "2004, QB values use 2012+)"), end: int = 2026,
                 force: bool = False,
                 players: bool = typer.Option(True, help="also player box scores and schedules (QB values); "
                                                         "the engine and its generator need only the play-by-play"),
                 refresh_latest: bool = typer.Option(True, help="re-download the last season even if cached")):
    """Download ESPN play-by-play (trimmed), player box scores and schedules via SportsDataverse
    (data/cfb/raw)."""
    from .cfb.data.download import download_season
    _log()
    for s in range(start, end + 1):
        for path in download_season(s, _cfb_data() / "raw", force or (refresh_latest and s == end), players=players):
            typer.echo(path)


@cfb.command("players")
def cfb_players(start: int = 2012, end: int = 2026,
                rushes: bool = typer.Option(True, help="count quarterback runs as quarterback plays")):
    """Passer / rusher ids (the play-by-play's, else matched by name to the box scores), quarterback
    plays and each team-game's starter: data/cfb/processed/{qb_plays,team_games,players}.parquet
    (runitback.cfb.data.players); prints the id coverage per season."""
    from .cfb.data.players import build_players
    _log()
    data = _cfb_data()
    summary = build_players(list(range(start, end + 1)), data / "raw", data / "processed", rushes=rushes)
    typer.echo(json.dumps(summary, indent=1))


@cfb.command("player-values")
def cfb_player_values(out: Path = typer.Option(Path("player_values/cfb"), help="output directory"),
                      start: int = typer.Option(2012, help="first season of plays"), end: int = 2026,
                      first_season: int = typer.Option(2014, help="first season with pv.parquet rows"),
                      rule: str = typer.Option("prev_starter", help="projected starter: prev_starter | "
                                                                    "prev_leader"),
                      jobs: int = 0):
    """Weekly quarterback values (EPA per play, adjusted and shrunk) and each team-game's starting-QB
    terms (pv.parquet, starters.parquet, usage.json, values_latest.csv; runitback.cfb.player_values).
    Needs `runitback cfb players` first."""
    import os

    import pandas as pd

    from .cfb import player_values as pv
    from .cfb.data.download import load
    from .cfb.data.players import game_days
    _log()
    data = _cfb_data()
    proc, seasons = data / "processed", list(range(start, end + 1))
    plays = pd.read_parquet(proc / "qb_plays.parquet")
    plays = plays[plays.season.isin(seasons)]
    tg = pd.read_parquet(proc / "team_games.parquet")
    schedule = load("schedule", seasons, data / "raw")
    games = pv.schedule_team_games(schedule, game_days(schedule), first_season)
    gv = pv.game_table(plays, tg[tg.season.isin(seasons)], games, jobs or os.cpu_count() or 1, rule=rule)
    pv.write_game_table(gv, out, pd.read_parquet(proc / "players.parquet"))
    typer.echo(f"{len(gv.pv)} team-games ({pv.upcoming_games(gv)} upcoming games), "
               f"{len(gv.fits)} weekly fits -> {out}")


@cfb.command("preprocess")
def cfb_preprocess(start: int = 2004, end: int = 2026,
                   min_agreement: float = typer.Option(0.95, help="drop games whose engine replay agrees on "
                                                                  "fewer of their transitions")):
    """Convert raw play-by-play to the engine/model format (data/cfb/processed) and report the engine
    replay agreement (also written to processed/replay.json)."""
    from .cfb.data.preprocess import preprocess as run
    _log()
    out = CFB_DATA / "processed"
    summary = run(list(range(start, end + 1)), CFB_DATA / "raw", out, min_agreement=min_agreement)
    (out / "replay.json").write_text(json.dumps(summary, indent=1))
    typer.echo(json.dumps({k: v for k, v in summary.items() if k != "misses"}, indent=1))


@cfb.command("train")
def cfb_train(out: Path = cfb_paths.runs_dir() / "prod", data: Path = CFB_DATA / "processed",
              val_season: int = typer.Option(None, help="hold out this season's weeks --val-week and later "
                                                        "(bowls included); later seasons are never seen"),
              val_week: int = 10, epochs: int = 10, max_games: int = 0, threads: int = 0,
              device: str = typer.Option("auto", help="auto, cpu, cuda, cuda:N or mps")):
    """Train the college generator (the NFL play transformer, team-level, on college plays)."""
    from .cfb.foundation import CFBGenerator
    _log()
    gen = CFBGenerator(val_week=val_week, epochs=epochs, device=device, max_games=max_games or None)
    ckpt = gen.train(data, out, val_season, threads or None)
    from .cfb.sim.sampler import attach_team_names  # the server lists schools from the checkpoint
    typer.echo(f"{len(attach_team_names(ckpt, data))} school names added to {ckpt}")
    typer.echo(ckpt)


@cfb.command("fetch-model")
def cfb_fetch_model(version: str = typer.Option(None, help="release version (default: the latest)"),
                    dest: Path = cfb_paths.default_checkpoint(), force: bool = False,
                    optional: bool = typer.Option(False, help="succeed without downloading if no college "
                                                              "football model has been released yet")):
    """Download a released, pre-trained college football model (no data download or training needed)."""
    from .cfb import release
    if optional and version is None and release.LATEST is None:
        typer.echo("no college football model released yet; skipping")
        return
    typer.echo(f"model ready: {release.fetch_model(dest, version, force)}")


@cfb.command("register-release")
def cfb_register_release(version: str = typer.Argument(..., help="new version, e.g. v0.1.0 (the tag is cfb-<version>)"),
                         ckpt: Path = typer.Option(..., help="the checkpoint attached to that release"),
                         file: Path = typer.Option(None, help="releases.json to edit (default: the installed package's; "
                                                              "pass src/runitback/cfb/releases.json in a checkout)")):
    """Add a published checkpoint to cfb/releases.json and make it the latest (what the Docker image bakes in)."""
    from .cfb.release import RELEASES_FILE
    from .cfb.release import register_release as run
    path = file or RELEASES_FILE
    rel = run(version, ckpt, path)
    typer.echo(json.dumps({"latest": rel["latest"], "file": str(path), **rel["models"][version]}, indent=1))


@cfb.command("sha256")
def cfb_sha256(ckpt: Path = cfb_paths.default_checkpoint()):
    """Print a checkpoint's SHA-256, for adding a release to runitback/cfb/release.py."""
    from .core.release import sha256
    typer.echo(f"{sha256(ckpt)}  {ckpt}")


@cfb.command("foundation")
def cfb_foundation(root: Path = typer.Option(Path("foundation/cfb"), help="fold directory"),
                   season: list[int] = typer.Option(None, help="fold (test season); repeat for several. "
                                                               "Default: the backtest's last 5 and the current"),
                   train: bool = typer.Option(True, help="train a fold that has no model"),
                   existing: bool = typer.Option(False, help="only add new games to the folds already in --root"),
                   data: Path = CFB_DATA / "processed", threads: int = 0):
    """College foundation folds (pbp32): train missing ones, embed every played game."""
    _log()
    from .cfb.foundation import CFB, prepare
    from .core.foundation import default_seasons, existing_folds
    if existing:
        season = existing_folds(root)
        train = False
    elif not season:
        season = default_seasons(CFB, data)
    for s, what in prepare(root, data, season, train=train, threads=threads or None).items():
        typer.echo(f"fold{s}: {what}")


# ---------------------------------------------------------------- college basketball

GENDER_OPT = typer.Option("cbb", help="cbb (men's) or wcbb (women's)")


def _college_dir(gender: str) -> Path:
    import os
    return Path(os.environ.get(f"RUNITBACK_{gender.upper()}_DATA", f"data/{gender}"))


@college.command("download")
def college_download(gender: str = GENDER_OPT, start: int = typer.Option(None, help="first season (default: the "
                                                                                     "gender's first with minutes)"),
                     end: int = 2027, force: bool = False):
    """Download ESPN player box scores (sportsdataverse) to data/<gender>/raw."""
    from .college.data import download_box, gender as get
    _log()
    g = get(gender)
    for s in range(start or g.first_season, end + 1):
        typer.echo(download_box(g, s, _college_dir(g.name) / "raw", force))


@college.command("players")
def college_players(gender: str = GENDER_OPT, start: int = typer.Option(None), end: int = 2027):
    """player_games, team_games and players tables (data/<gender>/processed; runitback.college.data)."""
    from .college.data import build_players, gender as get
    _log()
    g = get(gender)
    d = _college_dir(g.name)
    summary = build_players(g, list(range(start or g.first_season, end + 1)), d / "raw", d / "processed")
    typer.echo(json.dumps(summary, indent=1))


@college.command("lineups")
def college_lineups(gender: str = GENDER_OPT,
                    rule: str = typer.Option("dnp", help="dnp: the game's box-score roster minus players who "
                                                         "didn't play; previous: the last 3 games' players"),
                    live: bool = typer.Option(False, help="also project ESPN's upcoming games (current rosters, "
                                                          "/injuries): projected_lineups_upcoming.parquet"),
                    days: int = typer.Option(2, help="--live: today and the next DAYS - 1 days (US Eastern)")):
    """Projected rotations for every game: data/<gender>/processed/projected_lineups.parquet
    (runitback.college.lineups); prints the check vs who actually played."""
    import pandas as pd

    from .college.data import gender as get
    from .college.lineups import build_lineups
    from .college.live import live_lineups
    _log()
    g = get(gender).name
    proc = _college_dir(g) / "processed"
    typer.echo(build_lineups(proc, rule).round(3).to_string(index=False))
    if live:
        up = live_lineups(g, pd.read_parquet(proc / "player_games.parquet"), days=days)
        up.to_parquet(proc / "projected_lineups_upcoming.parquet", index=False)
        typer.echo(f"upcoming: {up.game_id.nunique()} games, {len(up)} players")


@college.command("cbbd")
def college_cbbd(season: list[int] = typer.Option(..., help="season(s) to fetch (2024 on)"),
                 reserve: int = typer.Option(25, help="stop when this many CBBD calls are left"),
                 max_calls: int = typer.Option(0, help="at most this many calls (0: no limit)")):
    """Men's CBBD plays with the ten on the floor, one /plays/date call per game day not yet cached
    (data/cbb/cbbd; needs CBBD_API_KEY and `runitback college players`)."""
    import os

    import pandas as pd

    from .college import cbbd_lineups as cl
    _log()
    key = os.environ.get(cl.KEY_ENV)
    if not key:
        raise typer.BadParameter(f"{cl.KEY_ENV} is not set")
    d = _college_dir("cbb")
    pg = pd.read_parquet(d / "processed" / "player_games.parquet", columns=["season", "game_date"])
    days = [x for s in season for x in cl.season_days(pg, s) if x < cl.today()]
    res = cl.fetch_days(days, d / "cbbd", key, reserve, max_calls or None)
    typer.echo(json.dumps(res | {"missing": len(res["missing"])}))


@college.command("player-values")
def college_player_values(gender: str = GENDER_OPT,
                          out: Path = typer.Option(None, help="output directory (default player_values/<gender>)"),
                          first_season: int = typer.Option(0, help="first season with pv.parquet rows "
                                                                   "(default: cbb 2012, wcbb 2017)"),
                          apm: bool = typer.Option(True, help="men's: adjusted plus-minus from the cached CBBD "
                                                              "days (data/cbb/cbbd) around the box values"),
                          fits_season: int = typer.Option(0, help="also write that season's weekly values "
                                                                  "(fits_<season>.parquet, for the swap test)"),
                          lineups: Path = typer.Option(None, help="projected rotations to sum (default "
                                                                  "<processed>/projected_lineups.parquet; "
                                                                  "projected_lineups_previous.parquet is the "
                                                                  "leak-free rule)"),
                          upcoming: Path = typer.Option(None, help="projected rotations of the upcoming games "
                                                                   "(`runitback college lineups --live`'s "
                                                                   "projected_lineups_upcoming.parquet; default "
                                                                   "<processed>/ if present): their pv rows")):
    """Weekly leak-free player values and each team-game's lineup values (pv.parquet, ppg.json,
    values_latest.csv; runitback.college.player_values). Needs `players` and `lineups` first."""
    import pandas as pd

    from .college import cbbd_lineups as cl
    from .college import player_values as pv
    from .college.data import gender as get
    _log()
    g = get(gender).name
    d = _college_dir(g)
    proc = d / "processed"
    pg = pd.read_parquet(proc / "player_games.parquet")
    tg = pd.read_parquet(proc / "team_games.parquet")
    proj = pd.read_parquet(lineups or proc / "projected_lineups.parquet")
    players = pd.read_parquet(proc / "players.parquet")
    poss = None
    if g == "cbb" and apm and (d / "cbbd").exists():
        # one season at a time: a season's cached days are about 1.5 GB of plays in memory, all of
        # them several times that (a game never spans two seasons, so the result is the same)
        parts, stats = [], {}
        for s in sorted(pg.season.unique()):
            plays = cl.load_days(d / "cbbd", cl.season_days(pg, int(s)))
            if len(plays):
                p, st = cl.season_possessions(plays, pg)
                parts.append(p)
                stats[int(s)] = st
            del plays
        if parts:
            poss = pd.concat(parts, ignore_index=True)
            poss.to_parquet(proc / "possessions.parquet", index=False)
            typer.echo(json.dumps(stats))
    upcoming = upcoming or proc / "projected_lineups_upcoming.parquet"
    up = pd.read_parquet(upcoming) if upcoming.exists() else None
    gv = pv.build(pg, tg, proj, first_season or pv.FIRST_SEASON[g], poss, players, apm_from=cl.FIRST_SEASON,
                  upcoming=up)
    pv.write_game_table(gv, out or Path(f"player_values/{g}"), players)
    if fits_season:
        typer.echo(pv.write_fits(gv, out or Path(f"player_values/{g}"), fits_season))
    n_up = int(gv.pv.game_id.isin(set(up.game_id.astype(str))).sum()) // 2 if up is not None else 0
    typer.echo(f"{len(gv.pv)} team-games ({n_up} upcoming games), {len(gv.fits)} weekly fits "
               f"-> {out or Path(f'player_values/{g}')}")


def _college_league(gender: str):
    from .nba.league import get_league
    from .college.data import gender as get
    return get_league(get(gender).name)


@college.command("pbp-download")
def college_pbp_download(gender: str = GENDER_OPT, start: int = typer.Option(None, help="first season (default: "
                                                                                         "the league's first)"),
                         end: int = 2027, force: bool = False):
    """Download ESPN play-by-play and schedules (sportsdataverse) to data/<gender>/raw."""
    from .nba.data.college import download_season
    _log()
    lg = _college_league(gender)
    for s in range(start or lg.first_season, end + 1):
        got = download_season(lg, s, _college_dir(lg.name) / "raw", force)
        typer.echo(f"{s}: {got[0] if got else 'not published'}")


@college.command("pbp-preprocess")
def college_pbp_preprocess(gender: str = GENDER_OPT, start: int = typer.Option(None), end: int = 2027,
                           jobs: int = typer.Option(1, help="seasons to process in parallel")):
    """Play-by-play to engine events (data/<gender>/processed: games, plays, ratings, teams) and the engine's
    replay agreement against the real games (replay.json)."""
    from .nba.data.college import preprocess
    _log()
    lg = _college_league(gender)
    d = _college_dir(lg.name)
    stats = preprocess(lg, list(range(start or lg.first_season, end + 1)), d / "raw", d / "processed", jobs=jobs)
    typer.echo(json.dumps(stats, indent=1))


@college.command("foundation")
def college_foundation(gender: str = GENDER_OPT,
                       root: Path = typer.Option(None, help="fold directory (default foundation/<gender>)"),
                       season: list[int] = typer.Option(None, help="fold (test season, the year it ends); repeat "
                                                                   "for several. Default: the last 5 complete and the current"),
                       train: bool = typer.Option(True, help="train a fold that has no model"),
                       existing: bool = typer.Option(False, help="only add new games to the folds already in --root "
                                                                 "(no training)"),
                       epochs: int = typer.Option(0, help="override the fold recipe's epochs (0 = the NBA recipe's)"),
                       threads: int = 0):
    """Foundation folds (pbp32) for the college wager models: train missing ones, embed new games."""
    from .core.foundation import default_seasons, existing_folds
    from .nba.foundation import GENERATORS, BasketballGenerator, prepare
    _log()
    lg = _college_league(gender)
    data = _college_dir(lg.name) / "processed"
    root = root or Path(f"foundation/{lg.name}")
    gen = BasketballGenerator(lg, epochs=epochs) if epochs else GENERATORS[lg.name]
    if existing:
        season = existing_folds(root)
        train = False
    elif not season:
        season = default_seasons(gen, data)
    for s, what in prepare(root, data, season, train=train, threads=threads or None, gen=gen).items():
        typer.echo(f"fold{s}: {what}")


# ---------------------------------------------------------------- WNBA (W1)

@wnba.command("download")
def wnba_download(start: int = typer.Option(2006, help="first season (calendar year; ESPN's play-by-play starts in 2006)"),
                  end: int = 2027, force: bool = False):
    """Download ESPN WNBA play-by-play (sportsdataverse releases) to data/wnba/raw."""
    from .nba.data.wnba import download_season
    _log()
    for s in range(start, end + 1):
        got = download_season(s, WNBA_DATA / "raw", force)
        typer.echo(f"{s}: {got or 'not published'}")


@wnba.command("players")
def wnba_players(start: int = 2006, end: int = 2027,
                 download: bool = typer.Option(True, help="first download the ESPN player box scores")):
    """On-court fives for every event, plus player_games and players tables (data/wnba/processed), as
    `runitback nba players`; needs `runitback wnba download` (the play-by-play) first."""
    from .nba.data.players import WNBA_PLAYERS, build_players, download_box
    _log()
    if download:
        for s in range(start, end + 1):
            download_box(s, WNBA_DATA / "raw", league=WNBA_PLAYERS)
    summary = build_players(list(range(start, end + 1)), WNBA_DATA / "raw", WNBA_DATA / "processed", WNBA_PLAYERS)
    typer.echo(json.dumps(summary, indent=1))


@wnba.command("lineups")
def wnba_lineups(roster: bool = typer.Option(True, help="candidates are the game's box-score roster (else the "
                                                          "team's last 5 games' rotation, injury DNPs removed only)"),
                 live: bool = typer.Option(False, help="also project ESPN's upcoming WNBA games (rosters, /injuries, "
                                                       "posted starters)")):
    """Projected pre-game lineups for every game in player_games.parquet (as `runitback nba lineups`, with the
    WNBA's 200 team minutes): data/wnba/processed/projected_lineups.parquet (and, with --live,
    projected_lineups_upcoming.parquet); prints the check vs actual."""
    from .nba.data.lineups import build_lineups
    from .nba.data.players import WNBA_PLAYERS
    _log()
    typer.echo(json.dumps(build_lineups(WNBA_DATA / "processed", roster=roster, live=live, league=WNBA_PLAYERS),
                          indent=1))


@wnba.command("player-values")
def wnba_player_values(out: Path = typer.Option(Path("player_values/wnba"), help="output directory"),
                       start: int = typer.Option(2006, help="first season of possessions"), end: int = 2027,
                       first_season: int = typer.Option(0, help="first season with pv.parquet rows (0: the "
                                                                "WNBA settings', runitback.nba.player_values)"),
                       jobs: int = 0, rebuild: bool = typer.Option(False, help="rebuild possessions.parquet"),
                       lineups: Path = typer.Option(None, help="projected lineups to sum (`runitback wnba lineups`' "
                                                    "projected_lineups.parquet); default the previous game's rotation"),
                       upcoming: Path = typer.Option(None, help="projected lineups of the upcoming games (`runitback "
                                                     "wnba lineups --live`' projected_lineups_upcoming.parquet): their "
                                                     "pv.parquet rows and the lineup editor's lineups.parquet")):
    """Weekly possession-level adjusted plus-minus with the WNBA's settings (WNBA_VALUES) and each team-game's
    lineup values (pv.parquet, slots.json, values_latest.csv), keyed as runitback.wager.wnba keys teams.
    Needs `runitback wnba players` first (and `runitback wnba lineups` for --lineups)."""
    import os

    import pandas as pd

    from .nba import player_values as pv
    _log()
    cfg = pv.WNBA_VALUES
    proc, raw = WNBA_DATA / "processed", WNBA_DATA / "raw"
    seasons = list(range(start, end + 1))
    path = proc / "possessions.parquet"
    poss = (pv.build_possessions(seasons, raw, proc, teams=cfg.teams) if rebuild or not path.exists()
            else pd.read_parquet(path))
    poss = poss[poss.season.isin(seasons)]
    poss, pg = pv.franchise_only(poss, pd.read_parquet(proc / "player_games.parquet"), cfg.teams)
    players = pd.read_parquet(proc / "players.parquet")
    proj = pv.projected_rotation(pd.read_parquet(lineups)) if lineups else None
    up = pd.read_parquet(upcoming) if upcoming and upcoming.exists() else None
    gv = pv.game_table(poss, pg, players, first_season or cfg.first_season, jobs or os.cpu_count() or 1,
                       lineups=proj, cfg=cfg.config(), upcoming=up)
    pv.write_game_table(gv, out, players)   # player_games' teams are already the wager model's keys
    n_up = 0 if gv.lineups is None else gv.lineups.game_id.nunique()
    typer.echo(f"{len(gv.pv)} team-games ({n_up} upcoming games), {len(gv.fits)} weekly fits -> {out}")


@wnba.command("preprocess")
def wnba_preprocess(start: int = 2006, end: int = 2027,
                    jobs: int = typer.Option(1, help="seasons to process in parallel")):
    """Play-by-play to engine events (data/wnba/processed: games, plays, ratings) and the engine's replay
    agreement against the real games (replay.json)."""
    from .nba.data.wnba import preprocess
    _log()
    stats = preprocess(list(range(start, end + 1)), WNBA_DATA / "raw", WNBA_DATA / "processed", jobs=jobs)
    typer.echo(json.dumps(stats, indent=1))


@wnba.command("foundation")
def wnba_foundation(root: Path = typer.Option(Path("foundation/wnba"), help="fold directory"),
                    season: list[int] = typer.Option(None, help="fold (test season, a calendar year); repeat for "
                                                                "several. Default: the last 5 complete and the current"),
                    train: bool = typer.Option(True, help="train a fold that has no model"),
                    existing: bool = typer.Option(False, help="only add new games to the folds already in --root "
                                                              "(no training)"),
                    epochs: int = typer.Option(0, help="override the fold recipe's epochs (0 = the WNBA recipe's: "
                                                       "runitback.nba.foundation.WNBA_EPOCHS)"),
                    data: Path = WNBA_DATA / "processed", threads: int = 0):
    """Foundation folds (pbp32) for the WNBA wager model: train missing ones, embed new games."""
    from .core.foundation import default_seasons, existing_folds
    from .nba.foundation import WNBA_GENERATOR, BasketballGenerator, prepare
    from .nba.league import WNBA
    _log()
    gen = BasketballGenerator(WNBA, epochs=epochs) if epochs else WNBA_GENERATOR
    if existing:
        season = existing_folds(root)
        train = False
    elif not season:
        season = default_seasons(gen, data)
    for s, what in prepare(root, data, season, train=train, threads=threads or None, gen=gen).items():
        typer.echo(f"fold{s}: {what}")


@cfb.command("wager-embeddings")
def cfb_wager_embeddings(root: Path = typer.Option(Path("foundation/cfb"), help="fold directory"),
                         season: list[int] = typer.Option(..., help="fold (test season); repeat for several"),
                         start: int = typer.Option(2004, help="first season of the schedule"), end: int = 2026):
    """Key each fold's pbp32 embeddings as the CFB wager model keys its teams (school names, FCS pooled):
    <root>/fold<S>/pbp_32_wager.parquet. Needs `runitback cfb download` (the schedule)."""
    _log()
    from .cfb.data.download import load
    from .cfb.foundation import write_wager_keys
    schedule = load("schedule", list(range(start, end + 1)), _cfb_data() / "raw")
    for s, n in write_wager_keys(root, season, schedule).items():
        typer.echo(f"fold{s}: {n} team-games")


if __name__ == "__main__":
    app()
