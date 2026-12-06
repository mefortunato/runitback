"""The handicap priced like a moneyline (the NHL's puck line): the model's probability of
covering, the market's, the backtest's scores and bets, and what the site shows."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from runitback.wager.backtest import baseline_fitter, payout, summarize, walk_forward
from runitback.wager.core.sport import Sport, get_sport, register_sport
from runitback.wager.handicap import handicap_record, with_handicap

from .conftest import TOY_SCHEMA, make_games

# the toy league with a puck line instead of a point spread, as the NHL's schema
HC_SCHEMA = dataclasses.replace(
    TOY_SCHEMA,
    market_spread=None,
    paired=(*TOY_SCHEMA.paired, ("puck_line_odds", "opp_puck_line_odds")),
    negated=("spread", "puck_line"),
    market_handicap="puck_line",
    market_handicap_odds=("puck_line_odds", "opp_puck_line_odds"),
)


def american(prob):
    """American odds for ``prob`` with a ~4.5% margin."""
    prob = np.clip(np.asarray(prob, dtype=float) * 1.0225, 0.01, 0.99)
    return np.where(prob >= 0.5, -100 * prob / (1 - prob), 100 * (1 - prob) / prob)


def with_puck_line(games: pd.DataFrame, sigma: float = 8.5) -> pd.DataFrame:
    """The market's favorite gives 7.5 points (the toy league's scale), priced from the
    market's expected margin (``spread``)."""
    # a pick'em gives the goals to one side of the game: the alphabetically first team
    gives = (games["spread"] > 0) | ((games["spread"] == 0) & (games["team"] < games["opp"]))
    line = np.where(gives, 7.5, -7.5)
    cover = scipy.stats.norm.cdf((games["spread"] - line) / sigma)
    return games.assign(
        puck_line=line, puck_line_odds=american(cover), opp_puck_line_odds=american(1 - cover)
    )


@pytest.fixture(scope="module")
def hc_sport():
    """Registered for this module only: tests elsewhere enumerate every sport and view."""
    from runitback.wager.core import sport as sport_module
    from runitback.wager.web import views as views_module

    register_sport(Sport(name="toyhc", schema=HC_SCHEMA, download=lambda **_: None))
    yield "toyhc"
    sport_module._registry.pop("toyhc", None)
    views_module._views.pop("toyhc", None)


@pytest.fixture(scope="module")
def hc_games():
    return with_puck_line(make_games(persistence=0.7))


@pytest.fixture(scope="module")
def results(hc_sport, hc_games):
    return walk_forward(hc_games, hc_sport, baseline_fitter(hc_sport, "elo"), [2023])


def test_model_prices_the_line_from_its_margin(hc_games, results):
    """P(cover) is P(margin > line) under the model's normal around its margin, with the
    sigma of its win probability (win prob = Phi(margin / sigma))."""
    margin, line = results["pred_margin"], results["puck_line"]
    z = scipy.stats.norm.ppf(results["win_prob"])
    clear = np.abs(margin) > 0.05
    sigma = np.median(margin[clear] / z[clear])
    np.testing.assert_allclose(margin[clear] / z[clear], sigma)
    np.testing.assert_allclose(
        results["handicap_prob"], scipy.stats.norm.cdf((margin - line) / sigma), atol=1e-9
    )
    rows = hc_games[hc_games["season"] == 2023].dropna(subset=["margin"])
    assert results["handicap_prob"].between(0, 1).all()
    assert len(results) == rows["game_id"].nunique()


def test_both_sides_sum_to_one(hc_sport, hc_games):
    games = hc_games[hc_games["season"] < 2024]
    fitter = baseline_fitter(hc_sport, "elo")
    from runitback.wager.core.splits import split_seasons

    predictor = fitter(games[games["season"] < 2023], split_seasons([2021, 2022], test=[]))
    predictor.update_state(games[games["season"] < 2023])
    day = games[(games["season"] == 2023) & (games["week"] == 1)]
    preds = predictor.predict(day).set_index(["game_id", "team"])
    for game_id, pair in preds.groupby(level="game_id"):
        assert pair["handicap_prob"].sum() == pytest.approx(1.0)
        assert pair["puck_line"].sum() == 0


def test_market_probability_is_no_vig(results):
    q = 1 / (1 + payout(results["puck_line_odds"]))
    o = 1 / (1 + payout(results["opp_puck_line_odds"]))
    np.testing.assert_allclose(results["market_handicap_prob"], q / (q + o))


def test_stored_backtest_gets_the_same_probabilities(results):
    """A backtest stored before the model gave ``handicap_prob`` gets it from each season's
    implied residual spread: the same numbers."""
    stored = results.drop(columns=["handicap_prob", "market_handicap_prob"])
    again = with_handicap(stored, HC_SCHEMA)
    np.testing.assert_allclose(again["handicap_prob"], results["handicap_prob"], atol=1e-9)
    np.testing.assert_allclose(again["market_handicap_prob"], results["market_handicap_prob"])


def test_record_bets_the_side_the_model_prefers_at_its_price():
    frame = pd.DataFrame(
        {
            "margin": [3.0, 1.0, -4.0, 2.0],
            "puck_line": [1.5, 1.5, -1.5, 1.5],
            "puck_line_odds": [150.0, 150.0, -200.0, 160.0],
            "opp_puck_line_odds": [-180.0, -180.0, 170.0, -190.0],
            # home covers in games 0 and 3 (won by 3 and 2 giving 1.5); the away side in 1 and 2
            "handicap_prob": [0.50, 0.45, 0.70, 0.30],
            "market_handicap_prob": [0.40, 0.40, 0.64, 0.37],
        }
    )
    record = handicap_record(frame, HC_SCHEMA, thresholds=(0, 0.06)).set_index("min_edge")
    # t=0: home +150 won (+1.5), home +150 lost (-1), home -200 lost (-1), away -190 lost (-1)
    assert record.loc[0, ["bets", "wins", "losses"]].tolist() == [4, 1, 3]
    assert record.loc[0, "units"] == pytest.approx(1.5 - 3)
    # t=0.06: only edges above 6 points: game 0 (+0.10) and game 3 (-0.07)
    assert record.loc[0.06, ["bets", "wins", "losses"]].tolist() == [2, 1, 1]
    assert record.loc[0.06, "units"] == pytest.approx(0.5)


def test_summary_scores_the_handicap(results):
    summary = summarize(results, HC_SCHEMA)
    hc = summary["handicap"]
    covered = (results["margin"] > results["puck_line"]).astype(float)
    assert hc["n"] == len(results)
    assert hc["brier"]["model"] == pytest.approx(((results["handicap_prob"] - covered) ** 2).mean())
    assert hc["brier"]["market"] == pytest.approx(
        ((results["market_handicap_prob"] - covered) ** 2).mean()
    )
    d = hc["brier"]["model"] - hc["brier"]["market"]
    assert hc["paired"]["d_brier"] == pytest.approx(d)
    assert hc["record"][0]["bets"] == len(results)
    # no spread in this schema: no ATS record
    assert "ats" not in summary


def test_sports_without_a_handicap_are_unchanged():
    assert "handicap" not in summarize(
        walk_forward(make_games(), "toy", baseline_fitter("toy", "home"), [2023]), TOY_SCHEMA
    )
    for sport in ("nfl", "nba", "mlb", "epl"):
        assert get_sport(sport).schema.market_handicap is None
    nhl = get_sport("nhl").schema
    assert (nhl.market_handicap, nhl.market_handicap_odds) == (
        "puck_line",
        ("puck_line_odds", "opp_puck_line_odds"),
    )


def test_site_shows_the_puck_line(hc_sport, hc_games, results):
    """Game pages carry the line, both probabilities, the pick and which side covered; the
    performance page the record and its calibration."""
    from runitback.wager.web.snapshot import Snapshot
    from runitback.wager.web.views import SportView, get_view, register_view

    toy = get_view("toy")
    view = register_view(dataclasses.replace(toy, sport=hc_sport, handicap_label="Puck line"))
    played = hc_games[hc_games["season"] < 2024]
    from runitback.wager.core.splits import split_seasons

    predictor = baseline_fitter(hc_sport, "elo")(played, split_seasons([2021, 2022, 2023], test=[]))
    snap = Snapshot(view, hc_games, predictor, results, toy.load_teams())
    assert snap.info()["handicap_label"] == "Puck line"

    upcoming = snap.upcoming()["games"]
    assert upcoming
    for game in upcoming:
        hc, pred = game["handicap"], game["prediction"]
        assert abs(hc["line"]) == 7.5 and set(hc) == {"line", "home", "away"}
        edge = pred["handicap_prob"] - pred["market_handicap_prob"]
        assert pred["hc_edge"] == pytest.approx(edge)
        assert pred["hc_pick"] == ("home" if edge > 0 else "away")

    game_id = str(results["game_id"].iloc[0])
    detail = snap.game(game_id)
    row = results.iloc[0]
    assert detail["prediction"]["handicap_prob"] == pytest.approx(row["handicap_prob"])
    covered = "home" if row["margin"] > row["puck_line"] else "away"
    assert detail["result"]["handicap_covered"] == covered

    perf = snap.performance()
    assert perf["handicap"]["n"] == len(results)
    assert set(perf["handicap_by_season"]) == {2023}
    assert {"model", "market"} <= set(perf["handicap_calibration"])
    assert isinstance(view, SportView)
