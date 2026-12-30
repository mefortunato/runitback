"""How far the exact solver's NHL player values are from LSQR's (nhl-solver-experiment.yml): the weekly
skater values (fits.parquet) and each team-game's lineup values (pv.parquet), by season, as markdown.

    python scripts/nhl_solver_compare.py player_values/lsqr player_values/exact --out compare.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def shift(a: pd.Series, b: pd.Series) -> dict:
    d = (a - b).abs()
    return {"n": len(d), "median": d.median(), "p99": d.quantile(0.99), "max": d.max(), "std": b.std(),
            "corr": np.corrcoef(a, b)[0, 1]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lsqr", type=Path)
    p.add_argument("exact", type=Path)
    p.add_argument("--out", type=Path, default=Path("compare.md"))
    args = p.parse_args()
    key = ["before", "side", "player_id"]
    f = pd.read_parquet(args.lsqr / "fits.parquet").merge(pd.read_parquet(args.exact / "fits.parquet"), on=key,
                                                          suffixes=("_l", "_e"), validate="1:1")
    year = pd.to_datetime(f.before, unit="D")
    f["season"] = year.dt.year + (year.dt.month >= 8)
    skaters = pd.DataFrame({s: shift(d.value_60_l, d.value_60_e) for s, d in f.groupby("season")}).T
    skaters.loc["all"] = shift(f.value_60_l, f.value_60_e)
    pv = pd.read_parquet(args.lsqr / "pv.parquet").merge(pd.read_parquet(args.exact / "pv.parquet"),
                                                         on=["game_id", "team"], suffixes=("_l", "_e"),
                                                         validate="1:1")
    cols = sorted((c[:-2] for c in pv.columns if c.endswith("_l")), key=lambda c: int(c.rsplit("_", 1)[1]))
    games = pd.DataFrame({c: shift(pv[f"{c}_l"], pv[f"{c}_e"]) for c in cols}).T
    text = "\n\n".join([
        "## Skater values per 60, |LSQR - exact|, by season (every weekly fit)",
        skaters.to_markdown(floatfmt=".4f"),
        "## Lineup values the model reads (goals per game), |LSQR - exact|",
        games.to_markdown(floatfmt=".4f"), ""])
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
