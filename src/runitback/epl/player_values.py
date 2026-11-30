"""Premier League player values and projected lineups, from the Fantasy Premier League appearances
(:mod:`runitback.epl.data.players`), for the wager model's ``_pv_*`` columns
(layout :data:`runitback.wager.epl.lineup.LINEUP`).

**Value.** A player's value is his FPL price over the cheapest a player of his position can cost
(:data:`REPLACEMENT`), in £m, and **the price is the one he had at his previous appearance**, never
the game's own (a price moves with the gameweek's results, so the game's own would carry what it is
meant to predict). A player with no earlier appearance is at replacement level (value 0). The price is
a crowd-and-algorithm quality estimate: it follows a player across clubs and seasons and prices in
what is known of form, which is what a squad's strength is made of. It is not a fit: there is nothing to
tune on, and no fitted value can leak.

**Lineup level.** A team-game's group level (GKP / DEF / MID / FWD) is the sum over the players who
played of value x the share of the match he played (minutes / 90), in price points: a lineup of the
league's best players is worth about 3x a mid-table one.

**Two lineups per game** (as H3 for the NHL):

- ``pv.parquet``, **projected, leak-free**: the team's *previous game's* lineup, the same players at
  the minutes they played, so a player hurt in it or transferred since stays in. There is no history of
  injury news or team sheets in the FPL data. Its change columns say how far that lineup is from the
  team's recent ones, which carries a long absence (a player out for a few games is out of the
  previous lineup, too) and nothing newer.
- ``pv_actual.parquet``, **the actual lineup, treated as known at team-sheet time**. This is a leak, as
  the NHL's actual starting goalie is, and documented the same way: teams announce their lineup about
  an hour before kickoff, so a closing line (the market arm: football-data's closing prices are at
  kickoff) has priced it in, and so can a prediction made then; it leaks against an opening line, and
  where a player is a late withdrawal. Only who played and for how long comes from the game; no
  result, goal or card does.

**Columns** (``_pv_0`` ...): the four group levels; two summaries (attack: MID + FWD, defense:
GKP + DEF) of the change vs the previous game's lineup (0 in ``pv.parquet``, whose lineup is the
previous game's); and each group's change vs the mean of the team's last ``recent`` lineups. A team's
first game in the table has no previous lineup: no row, so the model's missing flag says so.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..wager.epl.lineup import GROUPS, LINEUP

log = logging.getLogger(__name__)

# The cheapest price of each FPL position (£m): the value of a player of that position is his price over it.
REPLACEMENT = {"GKP": 4.0, "DEF": 4.0, "MID": 4.5, "FWD": 4.5}
MODES = ("projected", "actual")
FILES = {"projected": "pv.parquet", "actual": "pv_actual.parquet"}


def appearances(players: pd.DataFrame) -> pd.DataFrame:
    """Each appearance with the player's value going into it (``value``), his share of the match
    (``share``) and their product (``weighted``). The value is from the price at his previous
    appearance (``lag_price``), in time order (kickoff, then game id)."""
    app = players.sort_values(["player_id", "kickoff_time", "game_id"], kind="stable").copy()
    app["lag_price"] = app.groupby("player_id")["price"].shift(1)
    replacement = app["position"].map(REPLACEMENT)
    app["value"] = (app["lag_price"] - replacement).clip(lower=0).fillna(0.0)
    app["share"] = (app["minutes"] / 90).clip(upper=1.0)
    app["weighted"] = app["value"] * app["share"]
    return app


def team_game_levels(app: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game of the lineup's group levels (``GKP`` ... ``FWD``), with its ``season`` and
    ``kickoff_time``, in each team's playing order."""
    wide = app.pivot_table(
        index=["game_id", "team"], columns="position", values="weighted", aggfunc="sum", fill_value=0.0
    ).reindex(columns=list(GROUPS), fill_value=0.0)
    meta = app.groupby(["game_id", "team"]).agg(season=("season", "first"), kickoff_time=("kickoff_time", "min"))
    levels = meta.join(wide).reset_index()
    return levels.sort_values(["team", "kickoff_time", "game_id"], kind="stable").reset_index(drop=True)


def game_table(levels: pd.DataFrame, mode: str = "projected", recent: int = LINEUP.recent) -> pd.DataFrame:
    """The wager model's ``_pv_*`` rows (``game_id``, ``team``, ``season``, then the columns of
    :data:`~runitback.wager.epl.lineup.LINEUP`) for every team-game that has a previous game.

    ``mode`` ``"projected"``: the previous game's lineup (leak-free); ``"actual"``: the game's own lineup
    (known at team-sheet time: see the module docs). The change columns are against the mean of the team's
    last ``recent`` lineups before the game."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    cols = list(GROUPS)
    by_team = levels.groupby("team", sort=False)[cols]
    previous = by_team.shift(1)
    reference = by_team.transform(lambda s: s.shift(1).rolling(recent, min_periods=1).mean())
    has_previous = previous.notna().all(axis=1)
    current = levels[cols]
    if mode == "actual":
        level, since_last = current, current - previous
    else:
        level, since_last = previous, previous * 0.0
    change = level - reference
    out = pd.DataFrame({"game_id": levels["game_id"], "team": levels["team"], "season": levels["season"]})
    for i, group in enumerate(GROUPS):
        out[f"_pv_{i}"] = level[group]
    for j, (_, members) in enumerate(LINEUP.summaries):
        out[f"_pv_{len(GROUPS) + j}"] = since_last[list(members)].sum(axis=1)
    for i, group in enumerate(GROUPS):
        out[f"_pv_{LINEUP.changes[i]}"] = change[group]
    out = out[has_previous].reset_index(drop=True)
    pv = [c for c in out if c.startswith("_pv_")]
    out[pv] = out[pv].astype("float32")
    return out


def evaluate(levels: pd.DataFrame, projected: pd.DataFrame, actual: pd.DataFrame) -> dict:
    """What the two tables hold: how many team-games have a row, and how far the projection is from
    what happened (the correlation of each group's projected level with the actual one, and the mean
    absolute difference in price points)."""
    both = projected.merge(actual, on=["game_id", "team"], suffixes=("_p", "_a"))
    out = {"team_games": len(levels), "rows": len(projected), "share_with_row": len(projected) / len(levels)}
    for i, group in enumerate(GROUPS):
        p, a = both[f"_pv_{i}_p"], both[f"_pv_{i}_a"]
        out[f"{group}_corr"] = float(np.corrcoef(p, a)[0, 1])
        out[f"{group}_mad"] = float((p - a).abs().mean())
    return out


def build(players: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """``{"levels": ..., "projected": ..., "actual": ...}`` from an appearances table."""
    levels = team_game_levels(appearances(players))
    return {"levels": levels, **{mode: game_table(levels, mode) for mode in MODES}}


def write(tables: dict[str, pd.DataFrame], out: Path) -> dict:
    """Write ``pv.parquet`` and ``pv_actual.parquet`` (and the levels) to ``out``; returns :func:`evaluate`."""
    out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        tables[mode].to_parquet(out / FILES[mode], index=False)
    tables["levels"].to_parquet(out / "levels.parquet", index=False)
    return evaluate(tables["levels"], tables["projected"], tables["actual"])
