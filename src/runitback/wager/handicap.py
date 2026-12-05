"""A fixed handicap priced like a moneyline: hockey's puck line.

The NHL's betting market has no point spread. Its handicap is the puck line:
the favorite gives 1.5 goals, and both sides are priced like moneylines (the
favorite -1.5 at about +180, the underdog +1.5 at about -220). The schema
names the line (``market_handicap``: the line the row's team must beat, so
1.5 is that team -1.5) and its two prices (``market_handicap_odds``).

The model's probability that a side covers, ``handicap_prob``, comes from the
model itself (:class:`~runitback.wager.core.predictor.Predictor`): P(margin >
line) from its score distribution where it predicts one, else from a normal
distribution around its margin with the residual spread fit at training, the
same rule that prices a point spread's cover. The market's probability is
the line's two prices with the bookmaker's margin removed. Neither uses the
moneyline: ESPN's archived NHL moneylines before 2024-25 are mostly not
two-way prices (experiments/nhl/README.md), while its puck-line prices are
sound in every season.

The backtest scores both probabilities on the same games (Brier, the paired
difference with its 95% CI) and bets the side whose model probability beats
the market's at the posted price (:func:`handicap_record`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats

from .core.schema import GameSchema


def has_handicap(schema: GameSchema) -> bool:
    return bool(schema.market_handicap and schema.market_handicap_odds) and not schema.draws


def implied_sigma(results: pd.DataFrame) -> float:
    """The residual spread a normal model's rows were priced with: its win
    probability is Phi(margin / sigma), so sigma = margin / Phi^-1(win prob)
    (the median over rows whose margin is clear of zero). NaN without such
    rows."""
    margin = results["pred_margin"].to_numpy(dtype=float)
    z = scipy.stats.norm.ppf(np.clip(results["win_prob"].to_numpy(dtype=float), 1e-9, 1 - 1e-9))
    ok = np.isfinite(margin) & np.isfinite(z) & (np.abs(margin) > 0.05) & (np.abs(z) > 1e-3)
    return float(np.median(margin[ok] / z[ok])) if ok.any() else np.nan


def market_probability(rows: pd.DataFrame, schema: GameSchema) -> np.ndarray:
    """The market's probability that the row's team covers, from the two
    prices with the bookmaker's margin removed."""
    from .backtest import no_vig_probability

    team, opp = schema.market_handicap_odds
    return no_vig_probability(rows[team], rows[opp])


def with_handicap(results: pd.DataFrame, schema: GameSchema) -> pd.DataFrame:
    """``results`` with ``market_handicap_prob`` (the market's probability
    that the row's team covers) and, where the model's ``handicap_prob`` is
    missing (a backtest stored before the model produced it), that from each
    season's :func:`implied_sigma`: the probability the model would have
    given, for a model without a score distribution. Unchanged for a sport
    without a handicap or rows without its columns."""
    cols = [schema.market_handicap, *(schema.market_handicap_odds or ())]
    if not has_handicap(schema) or not len(results) or not all(c in results for c in cols):
        return results
    out = results.assign(market_handicap_prob=market_probability(results, schema))
    if "handicap_prob" not in out and {"pred_margin", "win_prob"} <= set(out):
        line = out[schema.market_handicap].to_numpy(dtype=float)
        prob = np.full(len(out), np.nan)
        for _, rows in out.groupby(schema.season):
            here = out.index.get_indexer(rows.index)
            sigma = implied_sigma(rows)
            margin = rows["pred_margin"].to_numpy(dtype=float)
            prob[here] = scipy.stats.norm.cdf((margin - line[here]) / sigma)
        out["handicap_prob"] = prob
    return out


def _lined(results: pd.DataFrame, schema: GameSchema) -> pd.DataFrame:
    cols = [schema.market_handicap, *schema.market_handicap_odds, schema.target]
    cols += ["handicap_prob", "market_handicap_prob"]
    if not all(c in results for c in cols):
        return results.iloc[:0]
    lined = results.dropna(subset=cols)
    # a whole-number line can push: those games are not scored
    return lined[lined[schema.target] != lined[schema.market_handicap]]


def handicap_record(
    results: pd.DataFrame, schema: GameSchema, thresholds=(0, 0.02, 0.05, 0.1)
) -> pd.DataFrame:
    """Bet the side whose model probability of covering beats the market's
    (no-vig) by more than ``t``, at that side's posted price.

    ``units`` / ``roi`` are profit at the posted odds, 1 unit per bet.
    """
    from .backtest import _record, payout

    lined = _lined(results, schema)
    edge = (lined["handicap_prob"] - lined["market_handicap_prob"]).to_numpy()
    covered = np.where(lined[schema.target] > lined[schema.market_handicap], 1, -1)
    team, opp = schema.market_handicap_odds
    odds = np.where(edge > 0, lined[team], lined[opp]).astype(float)
    rows = []
    for t in thresholds:
        bet = np.abs(edge) > t
        outcome = np.sign(edge[bet]) * covered[bet]
        profit = np.where(outcome > 0, payout(odds[bet]), -1.0)
        _record(rows, t, bet, outcome, profit)
    return pd.DataFrame(rows)


def handicap_summary(results: pd.DataFrame, schema: GameSchema) -> dict | None:
    """The handicap scored on the games with both prices and a model
    probability (one row per game; the home team's side).

    - ``brier``: the model's and the market's Brier score of the home side
      covering; ``paired``: model minus market with its 95% CI (negative:
      the model is better).
    - ``favorite_covered``: how often the side giving the goals covered.
    - ``record``: :func:`handicap_record`.
    """
    if not has_handicap(schema):
        return None
    lined = _lined(with_handicap(results, schema), schema)
    if lined.empty:
        return None
    covered = (lined[schema.target] > lined[schema.market_handicap]).to_numpy(dtype=float)
    model = lined["handicap_prob"].to_numpy(dtype=float)
    market = lined["market_handicap_prob"].to_numpy(dtype=float)
    diff = (model - covered) ** 2 - (market - covered) ** 2
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
    gives = lined[schema.market_handicap].to_numpy(dtype=float) > 0
    favorite = np.where(gives, covered, 1 - covered)
    return {
        "n": int(len(lined)),
        "brier": {
            "model": float(np.mean((model - covered) ** 2)),
            "market": float(np.mean((market - covered) ** 2)),
        },
        "paired": {"d_brier": float(diff.mean()), "d_brier_ci95": float(half)},
        "favorite_covered": float(favorite.mean()),
        "record": handicap_record(lined, schema).to_dict("records"),
    }


def format_handicap(summary: dict, name: str = "Handicap") -> str:
    record = pd.DataFrame(summary["record"]).set_index("min_edge")
    brier = ", ".join(f"{k} {v:.4f}" for k, v in summary["brier"].items())
    paired = summary["paired"]
    return (
        f"{name} ({summary['n']} games; the favorite covered "
        f"{summary['favorite_covered']:.1%}): Brier {brier}; model minus market "
        f"{paired['d_brier']:+.5f} ± {paired['d_brier_ci95']:.5f} (95% CI). Bets: model "
        "cover probability minus the market's (no-vig), profit at the posted odds\n"
        + record.to_string(float_format=lambda v: f"{v:.4f}")
    )
