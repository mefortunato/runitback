"""Compare two configurations' predictions season by season: margin RMSE, each market's Brier, the
paired per-game Brier difference with its 95% CI, and the gap to the market on the games with lines.

    python scripts/scaling_report.py <before_dir> <after_dir>      # each holds <season>.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _paired(d: pd.Series) -> str:
    d = d.dropna()
    return f"{d.mean():+.4f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.4f}"


def report(before: Path, after: Path) -> str:
    names = sorted({p.name for p in before.glob("[0-9]*.csv")} & {p.name for p in after.glob("[0-9]*.csv")})
    if not names:
        raise SystemExit("no season in both directories")
    lines = ["| season | market | n | Brier before | Brier after | after − before | market's Brier "
             "| before − market | after − market |", "|---|---|---|---|---|---|---|---|---|"]
    rmse = []
    for name in names:
        a, b = (pd.read_csv(d / name, low_memory=False).drop_duplicates("game_id").set_index("game_id")
                for d in (before, after))
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        if not (a.team == b.team).all():
            raise SystemExit(f"sides differ in {name}")
        e = [float(np.sqrt(((x.pred_margin - x.result) ** 2).mean())) for x in (a, b)]
        rmse.append(f"- {name[:-4]}: margin RMSE {e[0]:.2f} before, {e[1]:.2f} after ({len(a):,} games); "
                    f"SD of predicted margins {a.pred_margin.std():.1f} before, {b.pred_margin.std():.1f} after")
        half = pd.Series(0.5, index=a.index)
        markets = {
            "moneyline": ("win_prob", a.result, 0 * a.result, a.get("market_prob")),
            "spread": ("cover_prob", a.result, a.get("market_margin"), half),
            "total": ("over_prob", a.get("total"), a.get("total_line"), half),
        }
        for market, (col, value, line, price) in markets.items():
            if col not in a or value is None or line is None:
                continue
            ok = value.notna() & line.notna() & (value != line) & a[col].notna() & b[col].notna()
            y = (value > line)[ok].astype(float)
            sa, sb = (a[col][ok] - y) ** 2, (b[col][ok] - y) ** 2
            cells = [name[:-4], market, f"{len(y):,}", f"{sa.mean():.4f}", f"{sb.mean():.4f}", _paired(sb - sa)]
            sm = None if price is None else ((price[ok] - y) ** 2).dropna()
            if sm is None or len(sm) < 2:
                cells += ["", "", ""]
            else:
                cells += [f"{sm.mean():.4f} (n={len(sm):,})", _paired(sa[sm.index] - sm), _paired(sb[sm.index] - sm)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([*rmse, "", *lines])


if __name__ == "__main__":
    print(report(Path(sys.argv[1]), Path(sys.argv[2])))
