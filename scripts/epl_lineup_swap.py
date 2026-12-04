"""EPL swap test: does the wager model's prediction move the right way when one starter changes, at every
position?

Fits a lineup configuration of experiments/epl/wager.yaml (default `tf_pvc_actual`) on the seasons before
`--season`, then predicts every game of that season again with one change to the home team's lineup: its
starter of one position group (GKP, DEF, MID or FWD: the one who played the most minutes) replaced by

- `best` / `worst`: the group's best / worst regular (at least `--regular-minutes` minutes in the seasons
  before), at the starter's share of the match;
- `replacement`: a replacement-level player (value 0).

The change goes into the game's `_pv_*` row: the group's level, the attack / defense summary it is in (only in
a table of actual lineups) and its change vs the team's last 10 lineups. Writes one row per (game, group,
change) with the change in the home lineup's value and in the predicted margin, win and draw probabilities,
and prints the summary: a position passes when the margin and the win probability move with the value in
every game where the value moved (|change| > 0.05 price points).

    python scripts/epl_lineup_swap.py --season 2026 --out swap/swap_2026.csv
    python scripts/epl_lineup_swap.py --summary swap/swap_2026.csv
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("epl_swap")
KINDS = ("best", "worst", "replacement")
MIN_CHANGE = 0.05  # price points: smaller changes are not scored for direction


def regulars(
    app: pd.DataFrame, before_season: int, minutes: float
) -> dict[str, dict[str, float]]:
    """Per group, the value of its best and worst regular: players with at least ``minutes`` minutes before
    ``before_season``, valued at the price they had at their last appearance then."""
    from runitback.epl.player_values import REPLACEMENT

    old = app[app["season"] < before_season]
    total = old.groupby("player_id")["minutes"].sum()
    last = (
        old.sort_values(["kickoff_time", "game_id"])
        .groupby("player_id")
        .tail(1)
        .set_index("player_id")
    )
    out = {}
    for group, replacement in REPLACEMENT.items():
        ids = [
            p
            for p in total[total >= minutes].index
            if p in last.index and last.loc[p, "position"] == group
        ]
        value = (last.loc[ids, "price"] - replacement).clip(lower=0)
        if len(value):
            out[group] = {
                "best": float(value.max()),
                "worst": float(value.min()),
                "replacement": 0.0,
            }
    return out


def swap_delta(rows: pd.DataFrame, group: str, kind: str, refs: dict) -> float | None:
    """Change in the lineup's ``group`` level if its starter (most minutes) gets the value ``kind`` gives
    (his share of the match unchanged); None where the lineup has no player of the group. ``rows`` hold a
    lineup's ``position``, ``minutes``, ``value`` and ``share`` (as :func:`runitback.epl.player_values.appearances`)."""
    members = rows[rows["position"] == group]
    if members.empty or group not in refs:
        return None
    starter = members.loc[members["minutes"].idxmax()]
    return float((refs[group][kind] - starter["value"]) * starter["share"])


def pv_delta(delta: float, group: str, mode: str) -> np.ndarray:
    """The change ``delta`` in a group's level as a change to the team-game's ``_pv_*`` row: the level, the
    summary the group is in (a table of actual lineups only: a projected one has none) and its change
    vs the recent lineups."""
    from runitback.wager.epl.lineup import GROUPS, LINEUP

    out = np.zeros(LINEUP.width("pvc"))
    i = GROUPS.index(group)
    out[i] = delta
    out[LINEUP.changes[i]] = delta
    if mode == "actual":
        for j, (_, members) in enumerate(LINEUP.summaries):
            if group in members:
                out[len(GROUPS) + j] = delta
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--config", default="tf_pvc_actual")
    ap.add_argument(
        "--experiment", type=Path, default=Path("experiments/epl/wager.yaml")
    )
    ap.add_argument("--games", default="data/epl/games.csv")
    ap.add_argument("--players", default="data/epl/players.parquet")
    ap.add_argument("--regular-minutes", type=float, default=1500.0)
    ap.add_argument(
        "--max-epochs",
        type=int,
        help="override the configuration's training length (a smoke test)",
    )
    ap.add_argument(
        "--dates", type=int, help="only the first N dates of the season (a smoke test)"
    )
    ap.add_argument("--out", type=Path, default=Path("experiments/epl/swap.csv"))
    ap.add_argument("--summary", type=Path, help="only summarize an earlier --out file")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    if a.summary:
        print(summarize(pd.read_csv(a.summary)))
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import torch

    torch.set_num_threads(a.threads)
    from runitback.epl import player_values as pv
    from runitback.wager.backtest import transformer_fitter
    from runitback.wager.core.io import read_table
    from runitback.wager.core.schema import one_row_per_game, played
    from runitback.wager.core.splits import split_seasons
    from runitback.wager.core.sport import get_sport
    from runitback.wager.models.transformer import data as tdata

    cfg = yaml.safe_load(a.experiment.read_text())["configs"][a.config]
    path = cfg["model"]["lineup"]
    mode = "actual" if Path(path).name == pv.FILES["actual"] else "projected"
    schema = get_sport("epl").schema
    games = played(read_table(a.games), schema)
    history = games[games[schema.season] < a.season]
    fitter = transformer_fitter("epl", max_epochs=a.max_epochs or cfg.get("max_epochs", 100),
                                patience=cfg.get("patience", 10), model=cfg.get("model") or {}, **(cfg.get("fit") or {}))  # fmt: skip
    log.info("fitting %s on the seasons before %d", a.config, a.season)
    predictor = fitter(history, split_seasons(history[schema.season].unique(), test=[]))
    table = tdata._read_pbp(path)

    app = pv.appearances(pd.read_parquet(a.players))
    refs = regulars(app, a.season, a.regular_minutes)
    log.info(
        "best / worst regular values: %s",
        {g: (round(r["best"], 1), round(r["worst"], 1)) for g, r in refs.items()},
    )
    levels = pv.team_game_levels(app)
    previous = levels.groupby("team", sort=False)["game_id"].shift(1)
    previous_of = dict(zip(zip(levels["game_id"], levels["team"]), previous))
    lineups = {k: g for k, g in app.groupby(["game_id", "team"])}

    def delta(game_id: str, team: str, group: str, kind: str) -> np.ndarray | None:
        source = game_id if mode == "actual" else previous_of.get((game_id, team))
        rows = lineups.get((source, team)) if isinstance(source, str) else None
        change = None if rows is None else swap_delta(rows, group, kind, refs)
        return None if change is None else pv_delta(change, group, mode)

    from runitback.wager.epl.lineup import GROUPS

    pv_cols = [
        f"_pv_{i}" for i in range(len(table.columns)) if f"_pv_{i}" in table.columns
    ]
    current = games[games[schema.season] == a.season]
    rows_out = []
    for date in sorted(current[schema.date].unique())[: a.dates]:
        known = pd.concat([history, current[current[schema.date] < date]])
        predictor.update_state(known)
        day = one_row_per_game(
            current[current[schema.date] == date], schema
        ).reset_index(drop=True)
        ids = tdata.game_keys(day[schema.game_id])
        base = predictor.predict(day)
        for group in GROUPS:
            for kind in KINDS:
                idx, deltas, at = [], [], []
                for i, (gid, team) in enumerate(zip(ids, day[schema.team])):
                    d = delta(gid, team, group, kind)
                    if d is not None and (gid, team) in table.index:
                        idx.append((gid, team))
                        deltas.append(d)
                        at.append(i)
                if not idx:
                    continue
                deltas = np.array(deltas, dtype=np.float32)
                saved = table.loc[idx, pv_cols].copy()
                table.loc[idx, pv_cols] = saved.to_numpy() + deltas
                try:
                    pred = predictor.predict(day)
                finally:
                    table.loc[idx, pv_cols] = saved.to_numpy()
                for (gid, _), d, i in zip(idx, deltas, at):
                    rows_out.append({
                        "game_id": gid, "date": date, "group": group, "kind": kind,
                        "d_value": float(d[GROUPS.index(group)]),
                        "d_margin": float(pred.pred_margin.iloc[i] - base.pred_margin.iloc[i]),
                        "d_win": float(pred.win_prob.iloc[i] - base.win_prob.iloc[i]),
                        "d_draw": float(pred.draw_prob.iloc[i] - base.draw_prob.iloc[i]),
                    })  # fmt: skip
        log.info("%s: %d rows", date, len(rows_out))
    df = pd.DataFrame(rows_out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    text = summarize(df)
    a.out.with_suffix(".md").write_text(text + "\n")
    print(text)


def summarize(df: pd.DataFrame) -> str:
    """Per (group, change): games, the mean change in the lineup's value and in margin / win / draw with 95% CIs
    and the share of games (where the value moved by more than MIN_CHANGE) in which the margin and the win
    probability moved the same way; a row passes when every one of them did."""
    header = (
        "| position | change | games | Δ value (price points) | Δ margin (goals) | Δ win prob | Δ draw prob "
        "| margin right way | win right way | pass |"
    )
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|"]

    def mean_ci(x: pd.Series) -> str:
        half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        return f"{x.mean():+.4f} ± {half:.4f}"

    passes = []
    for (group, kind), g in df.groupby(["group", "kind"], sort=False):
        moved = g[g["d_value"].abs() > MIN_CHANGE]
        sign = np.sign(moved["d_value"])
        right_margin = (
            float((np.sign(moved["d_margin"]) == sign).mean()) if len(moved) else np.nan
        )
        right_win = (
            float((np.sign(moved["d_win"]) == sign).mean()) if len(moved) else np.nan
        )
        ok = len(moved) > 0 and right_margin == 1.0 and right_win == 1.0
        passes.append(ok)
        lines.append(f"| {group} | {kind} | {len(g)} ({len(moved)} moved) | {mean_ci(g['d_value'])} | "
                     f"{mean_ci(g['d_margin'])} | {mean_ci(g['d_win'])} | {mean_ci(g['d_draw'])} | "
                     f"{right_margin:.1%} | {right_win:.1%} | {'yes' if ok else 'NO'} |")  # fmt: skip
    verdict = "every position moves the prediction the right way" if passes and all(passes) else "NOT every position moves the prediction the right way"  # fmt: skip
    return (
        "\n".join(lines)
        + f"\n\n**{verdict}** ({sum(passes)} of {len(passes)} position/change rows pass).\n"
    )


if __name__ == "__main__":
    main()
