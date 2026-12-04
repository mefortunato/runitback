"""The Premier League in the web app: its view, and a snapshot's three-way predictions, results and markets."""

import numpy as np
import pandas as pd
import pytest

from runitback.wager.core.sport import get_sport
from runitback.wager.epl.data.teams import CLUBS, load_teams
from runitback.wager.web.snapshot import Snapshot, winner_side
from runitback.wager.web.views import BUILTIN_VIEWS, TEAM_COLUMNS, get_view


@pytest.fixture(scope="module")
def snapshot():
    """A snapshot with just what the row-level methods read."""
    snap = Snapshot.__new__(Snapshot)
    snap.schema = get_sport("epl").schema
    snap.view = get_view("epl")
    return snap


def row(**values):
    base = {
        "goals": 2, "opp_goals": 1, "result": 1.0, "total": 3.0, "total_line": 2.5, "spread_line": 0.75,
        "moneyline": -150.0, "draw_moneyline": 280.0, "opp_moneyline": 400.0,
    }  # fmt: skip
    return pd.Series({**base, **values})


def test_the_view_is_registered_and_covers_every_club():
    assert "epl" in BUILTIN_VIEWS
    teams = get_view("epl").load_teams()
    assert tuple(teams.columns) == TEAM_COLUMNS
    assert set(teams["team"]) == {code for code, _ in CLUBS.values()}
    assert teams["team"].is_unique and teams["color"].str.fullmatch(r"#[0-9A-F]{6}").all()
    assert load_teams().equals(teams)


def test_every_stat_reads_a_games_column():
    games = pd.DataFrame({c: [1.0, 2.0] for c in get_sport("epl").schema.stats})
    for stat in get_view("epl").stats:
        assert stat.value(games).notna().all(), stat.key


def test_a_level_game_is_a_draw_only_where_the_sport_has_them():
    assert winner_side(0.0, draws=True) == "draw" and winner_side(0.0) == "push"
    assert winner_side(2.0, draws=True) == "home" and winner_side(-1.0, draws=True) == "away"


def test_lines_carry_the_draw_price_and_need_all_three(snapshot):
    assert snapshot._lines(row())["moneyline"] == {"home": -150.0, "away": 400.0, "draw": 280.0}
    assert snapshot._lines(row(draw_moneyline=np.nan))["moneyline"] is None


def test_result_of_a_level_game_is_a_draw_and_has_no_cover(snapshot):
    drawn = snapshot._result(row(goals=1, opp_goals=1, result=0.0, total=2.0))
    assert drawn["winner"] == "draw" and drawn["covered"] is None and drawn["went"] == "under"
    home = snapshot._result(row())
    assert home["winner"] == "home" and home["covered"] is None and home["went"] == "over"


def test_three_way_prediction_sets_the_model_beside_the_market(snapshot):
    header = {"moneyline": snapshot._lines(row())["moneyline"], "total_line": 2.5, "spread": 0.75}
    pred = pd.Series({"pred_margin": 0.9, "win_prob": 0.50, "draw_prob": 0.30, "pred_total": 2.8, "over_prob": 0.55})
    out = snapshot._prediction_three_way(pred, header)
    assert out["away_prob"] == pytest.approx(0.20)
    market = [out["market_prob"], out["market_draw_prob"], out["market_away_prob"]]
    assert sum(market) == pytest.approx(1.0) and market[0] > market[1] > market[2]
    # the pick is the outcome furthest above the market's, and only if it is above
    edges = {"home": 0.50 - market[0], "draw": 0.30 - market[1], "away": 0.20 - market[2]}
    best = max(edges, key=edges.get)
    assert out["ml_pick"] == (best if edges[best] > 0 else None)
    if out["ml_pick"]:
        assert out["ml_edge"] == pytest.approx(edges[best])
    assert out["edge"] is None and out["ats_pick"] is None  # no pick against the Asian handicap
    assert out["total"] == 2.8 and out["total_edge"] == pytest.approx(0.3) and out["ou_pick"] == "over"


def test_a_prediction_without_prices_has_no_market_numbers(snapshot):
    pred = pd.Series({"pred_margin": 0.0, "win_prob": 0.4, "draw_prob": 0.3})
    out = snapshot._prediction_three_way(pred, {"moneyline": None, "total_line": None, "spread": None})
    assert out["market_prob"] is None and out["ml_pick"] is None and out["ou_pick"] is None
    assert out["away_prob"] == pytest.approx(0.3)


def test_prediction_dispatches_on_the_schema(snapshot):
    header = {"moneyline": None, "total_line": None, "spread": None}
    pred = pd.Series({"pred_margin": 0.0, "win_prob": 0.4, "draw_prob": 0.3})
    assert "draw_prob" in snapshot._prediction(pred, header)


def test_the_challenge_has_no_two_way_moneyline_for_football(snapshot):
    snapshot.pool = pd.DataFrame(
        {"game_id": ["g"], "team": ["LIV"], "pred_total": [2.7]}
    ).set_index("game_id", drop=False)
    snapshot._markets = {}
    snapshot._row = lambda game_id, team=None: row()
    assert snapshot.markets("g") == ["total"]
