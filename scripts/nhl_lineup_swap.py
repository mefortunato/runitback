"""NHL swap test: does the wager model's prediction move the right way when one starter changes, at every
position, the starting goalie included?

Fits a wager configuration with the player values (default ``prod_pvc_e4``, experiments/nhl/wager.yaml) on
the seasons before ``--season`` (or assembles it from its ensemble members, ``--members``), then predicts
every game of that season again with one change to the home team's projected lineup (H3,
``projected_lineups.parquet``, the previous game's starting goalie): the top-ranked forward, the top
defenseman or the starting goalie replaced by

- ``best`` / ``worst``: the group's best / worst regular in the fit before the season (skaters: offense plus
  defense xG per 60, at least ``--regular-minutes`` on ice in the window; goalies: GSAx per shot, at least
  ``--regular-shots`` shots), playing his slot;
- ``replacement``: a replacement-level skater (value 0) in his slot, or a league-average goalie;
- ``out``: a skater ruled out, so his group-mates below him move up a slot; the starting goalie replaced
  by the team's backup (the other goalie with the most starts in its last 10 games, leak-free).

The change goes into the game's ``_pv_*`` row (levels, previous-game summaries and changes vs the team's
last 10 lineups) through the week's values (``runitback.nhl.player_values``: the weekly fits that
``pv.parquet`` was built from, ``fits.parquet`` / ``goalie_fits.parquet``). Writes one row per (game,
group, change) with the change in home value, margin, win probability and total, and prints the summary
table: a position passes when the margin and the win probability move with the value in every game where
the value moved (|Δ| > 0.01 goals).

    python scripts/nhl_lineup_swap.py --season 2026 --out swap/swap_2026.csv
    python scripts/nhl_lineup_swap.py --summary swap/swap_2026.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("nhl_swap")
KINDS = ("best", "worst", "replacement", "out")
GROUPS = ("F", "D", "G")
MIN_CHANGE = 0.01      # goals of value: smaller changes are not scored for direction


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--config", default="prod_pvc_e4")
    ap.add_argument("--experiment", type=Path, default=Path("experiments/nhl/wager.yaml"))
    ap.add_argument("--games", default="data/nhl/games.csv")
    ap.add_argument("--data", type=Path, default=Path("data/nhl/processed"))
    ap.add_argument("--values", type=Path, default=Path("player_values/nhl"))
    ap.add_argument("--regular-minutes", type=float, default=1500.0)
    ap.add_argument("--regular-shots", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=Path("experiments/nhl/wager/swap.csv"))
    ap.add_argument("--summary", type=Path, help="only summarize an earlier --out file")
    ap.add_argument("--members", type=Path, help="the config's ensemble members for --season (wager_arm.py "
                    "--member): assembled instead of fitting the config here")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    if a.summary:
        print(summarize(pd.read_csv(a.summary)))
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import torch

    torch.set_num_threads(a.threads)
    from runitback.nhl import player_values as pv
    from runitback.wager.backtest import transformer_fitter
    from runitback.wager.core.io import read_table
    from runitback.wager.core.schema import one_row_per_game, played
    from runitback.wager.core.splits import split_seasons
    from runitback.wager.core.sport import get_sport
    from runitback.wager.models.transformer import data as tdata
    from runitback.wager.nhl.data.download import MOVES

    cfg = yaml.safe_load(a.experiment.read_text())["configs"][a.config]
    schema = get_sport("nhl").schema
    games = played(read_table(a.games), schema)
    history = games[games[schema.season] < a.season]
    if a.members:
        from runitback.wager.web.split import arm_predictor

        log.info("assembling %s for %d from %s", a.config, a.season, a.members)
        predictor = arm_predictor(games, "nhl", cfg, a.season, a.members)
    else:
        log.info("fitting %s on the seasons before %d", a.config, a.season)
        fitter = transformer_fitter("nhl", max_epochs=cfg.get("max_epochs", 100), patience=cfg.get("patience", 10),
                                    model=cfg.get("model") or {}, **(cfg.get("fit") or {}))
        predictor = fitter(history, split_seasons(history[schema.season].unique(), test=[]))
    pv_path = tdata.pbp_fold_path(cfg["model"]["lineup"], a.season)
    table = tdata._read_pbp(pv_path)

    # the season's projected lineups (previous starter), weekly values and usage, as player-values built them
    proj = pd.read_parquet(a.data / "projected_lineups.parquet")
    proj = proj[proj.season == a.season]
    lu = pv.from_projected(proj, "prev")
    lu = lu.assign(key_game=lu.game_id.astype(str), key_team=lu.team.map(lambda t: MOVES.get(t, t)))
    dates = proj.drop_duplicates("game_id").set_index("game_id").game_date.astype(str).str[:10]
    rows_of = {(g, t): list(zip(d.group, d["rank"].astype(int), d.player_id.astype(int)))
               for (g, t), d in lu.groupby(["key_game", "key_team"])}
    week_of = {str(g): pv.week_start(pv.day_number(d)) for g, d in dates.items()}
    played_lu = pd.read_parquet(a.data / "played_lineups.parquet")
    backup = {(str(g), MOVES.get(t, t)): p for (g, t), p in pv.backup_goalies(played_lu).items()}
    fits = pd.read_parquet(a.values / "fits.parquet")
    gfits = pd.read_parquet(a.values / "goalie_fits.parquet")
    weeks = sorted(set(week_of.values()))
    fits, gfits = fits[fits.before.isin(weeks)], gfits[gfits.before.isin(weeks)]
    vals = {w: dict(zip(zip(f.side, f.player_id), f.value_60)) for w, f in fits.groupby("before")}
    gvals = {w: dict(zip(f.player_id.astype(int), f.value_shot)) for w, f in gfits.groupby("before")}
    use = json.loads((a.values / "usage.json").read_text())
    toi, shots_pg = use["toi"][str(a.season)], use["shots"][str(a.season)]
    first = min(weeks)
    refs = pv.swap_refs(fits[fits.before == first], gfits[gfits.before == first], a.regular_minutes,
                        a.regular_shots)
    players = pd.read_parquet(a.data / "players.parquet")
    names = dict(zip(players.player_id, players.name))
    for (g, k), p in sorted(refs.items()):
        log.info("%s %s regular: %s", g, k, names.get(p, p))
    missing = {t for _, t in rows_of} - set(table.index.get_level_values(1))
    if missing:
        raise SystemExit(f"teams of the projected lineups not in {pv_path}: {sorted(missing)}")

    def delta(game_id: str, team: str, group: str, kind: str) -> np.ndarray | None:
        rows = rows_of.get((game_id, team))
        w = week_of.get(game_id)
        if rows is None or w not in vals:
            return None
        new = pv.swap_lineup(rows, group, kind, refs.get((group, kind)), backup.get((game_id, team)))
        if new is None:
            return None
        return pv.swap_delta(rows, new, vals[w], gvals.get(w, {}), toi, shots_pg)

    n = len(pv.GROUP_COLUMNS)
    n_sum = len(pv.LINEUP.summaries)
    current = games[games[schema.season] == a.season]
    pv_cols = list(pv.PV_COLUMNS)
    rows_out = []
    for date in sorted(current[schema.date].unique()):
        known = pd.concat([history, current[current[schema.date] < date]])
        predictor.update_state(known)
        day = one_row_per_game(current[current[schema.date] == date], schema)
        teams = set(predictor.model.teams)
        day = day[day[schema.team].isin(teams) & day[schema.opp].isin(teams)].reset_index(drop=True)
        if day.empty:
            continue
        ids = tdata.game_keys(day[schema.game_id])
        base = predictor.predict(day)
        for group in GROUPS:
            for kind in KINDS:
                idx, ds, at = [], [], []
                for i, (gid, team) in enumerate(zip(ids, day[schema.team])):
                    d = delta(gid, team, group, kind)
                    if d is None or (gid, team) not in table.index:
                        continue
                    idx.append((gid, team))
                    ds.append(d)
                    at.append(i)
                if not idx:
                    continue
                ds = np.array(ds, dtype=np.float32)
                saved = table.loc[idx, pv_cols].copy()
                table.loc[idx, pv_cols] = saved.to_numpy() + ds
                try:
                    pred = predictor.predict(day)
                finally:
                    table.loc[idx, pv_cols] = saved.to_numpy()
                for (gid, _), d, i in zip(idx, ds, at):
                    rows_out.append(dict(
                        game_id=gid, date=date, group=group, kind=kind,
                        ref=names.get(refs.get((group, kind)), "") if kind in ("best", "worst") else "",
                        d_value=float(d[:n].sum()), d_off=float(d[n]), d_def=float(d[n + 1]),
                        d_goalie=float(d[n + 2]) if n_sum > 2 else 0.0,
                        d_margin=float(pred.pred_margin.iloc[i] - base.pred_margin.iloc[i]),
                        d_win=float(pred.win_prob.iloc[i] - base.win_prob.iloc[i]),
                        d_total=float(pred.pred_total.iloc[i] - base.pred_total.iloc[i])
                        if "pred_total" in pred else np.nan))
        log.info("%s: %d rows", date, len(rows_out))
    df = pd.DataFrame(rows_out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    text = summarize(df)
    a.out.with_suffix(".md").write_text(text + "\n")
    print(text)


def summarize(df: pd.DataFrame) -> str:
    """Per (group, change): games, mean Δ value / margin / win / total with 95% CIs, and the share of games
    (with |Δ value| > MIN_CHANGE) where margin and win probability move with the value."""
    def ci(x):
        return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0

    lines = [f"{df.game_id.nunique()} games; one change to the home team's projected lineup.", "",
             "| group | change | regular | games | Δ value | Δ home margin | Δ home win | Δ total | right way |",
             "|---|---|---|---|---|---|---|---|---|"]
    ok = True
    for g in GROUPS:
        for k in KINDS:
            d = df[(df.group == g) & (df.kind == k)]
            if d.empty:
                continue
            nz = d[d.d_value.abs() > MIN_CHANGE]
            right = (np.sign(nz.d_margin) == np.sign(nz.d_value)) & (np.sign(nz.d_win) == np.sign(nz.d_value))
            share = right.mean() if len(nz) else np.nan
            ok &= bool(len(nz) == 0 or right.all())
            ref = d.ref.dropna().iloc[0] if "ref" in d and d.ref.notna().any() else ""
            lines.append(f"| {g} | {k} | {ref} | {len(d)} | {d.d_value.mean():+.3f} | "
                         f"{d.d_margin.mean():+.3f} ± {ci(d.d_margin):.3f} | {d.d_win.mean():+.4f} ± {ci(d.d_win):.4f} | "
                         f"{d.d_total.mean():+.3f} ± {ci(d.d_total):.3f} | {share:.1%} |")
    lines += ["", f"**Every position moves the prediction the right way: {'yes' if ok else 'no'}.**"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
