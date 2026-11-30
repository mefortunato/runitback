import numpy as np
import pandas as pd
import pytest

from runitback.epl import player_values as pv
from runitback.wager.epl.lineup import GROUPS, LINEUP


def appearance(game, team, player, position, minutes, price, kickoff, season=2025):
    return {"season": season, "game_id": game, "team": team, "player_id": player, "position": position,
            "minutes": minutes, "price": price, "kickoff_time": kickoff}  # fmt: skip


def lineup(game, team, kickoff, prices, minutes=90):
    """A fixed lineup: a keeper, a defender, a midfielder and a forward with ids team-based."""
    positions = ["GKP", "DEF", "MID", "FWD"]
    return [
        appearance(game, team, f"{team}{i}", pos, minutes, price, kickoff)
        for i, (pos, price) in enumerate(zip(positions, prices))
    ]


@pytest.fixture
def players():
    """Team A over four games (the price of its forward rises), team B over two."""
    rows = []
    for n, prices in enumerate(
        [
            (4.5, 5.0, 8.0, 10.0),
            (4.5, 5.0, 8.5, 11.0),
            (4.5, 5.0, 8.5, 12.0),
            (4.5, 5.0, 8.5, 13.0),
        ]
    ):
        rows += lineup(f"g{n}A", "A", f"2025-08-{10 + n}T14:00:00Z", prices)
        rows += lineup(
            f"g{n}B", "B", f"2025-08-{10 + n}T14:00:00Z", (4.0, 4.0, 4.5, 4.5)
        )
    return pd.DataFrame(rows)


def test_a_players_value_is_his_previous_price_over_the_cheapest_of_his_position(
    players,
):
    app = pv.appearances(players).set_index(["game_id", "player_id"])
    # his first appearance has no earlier price: replacement level
    assert app.loc[("g0A", "A3"), "value"] == 0
    # later ones use the price he had at his previous appearance, not the game's own
    assert (
        app.loc[("g1A", "A3"), "lag_price"] == 10.0
        and app.loc[("g1A", "A3"), "value"] == 10.0 - 4.5
    )
    assert app.loc[("g3A", "A3"), "value"] == 12.0 - 4.5  # not 13.0 - 4.5
    # a goalkeeper's replacement is 4.0, a midfielder's 4.5
    assert (
        app.loc[("g1A", "A0"), "value"] == 0.5
        and app.loc[("g1A", "A2"), "value"] == 8.0 - 4.5
    )
    assert (app["value"] >= 0).all()


def test_the_level_is_value_times_the_share_of_the_match_played(players):
    players.loc[(players.player_id == "A3") & (players.game_id == "g1A"), "minutes"] = (
        45
    )
    levels = pv.team_game_levels(pv.appearances(players)).set_index(["game_id", "team"])
    assert levels.loc[("g1A", "A"), "FWD"] == pytest.approx((10.0 - 4.5) * 0.5)
    assert levels.loc[("g1A", "A"), "MID"] == pytest.approx(8.0 - 4.5)
    assert list(levels.columns[-4:]) == list(GROUPS)


def test_projected_rows_are_the_previous_games_lineup_actual_rows_the_games_own(
    players,
):
    levels = pv.team_game_levels(pv.appearances(players))
    actual = pv.game_table(levels, "actual").set_index(["game_id", "team"])
    projected = pv.game_table(levels, "projected").set_index(["game_id", "team"])
    # a team's first game has no previous lineup: no row either way
    assert ("g0A", "A") not in actual.index and ("g0A", "A") not in projected.index
    fwd = GROUPS.index("FWD")
    # actual: the forward's value going into g2A is the price he had in g1A (11.0)
    assert actual.loc[("g2A", "A"), f"_pv_{fwd}"] == pytest.approx(11.0 - 4.5)
    # projected: the previous game's lineup with its values, i.e. g1A's own level (10.0 going into it)
    assert projected.loc[("g2A", "A"), f"_pv_{fwd}"] == pytest.approx(10.0 - 4.5)
    assert (
        projected.loc[("g2A", "A"), f"_pv_{fwd}"]
        == actual.loc[("g1A", "A"), f"_pv_{fwd}"]
    )
    assert list(actual.columns[1:]) == LINEUP.columns  # after the season


def test_changes_are_against_the_mean_of_the_teams_previous_lineups(players):
    levels = pv.team_game_levels(pv.appearances(players))
    actual = pv.game_table(levels, "actual").set_index(["game_id", "team"])
    fwd = LINEUP.changes[GROUPS.index("FWD")]
    # forward levels of A: 0 (g0A), 5.5, 6.5, 7.5 (g1A..g3A, prices lagged); before g3A the mean is (0 + 5.5 + 6.5) / 3
    assert actual.loc[("g3A", "A"), f"_pv_{fwd}"] == pytest.approx(
        7.5 - (0 + 5.5 + 6.5) / 3
    )
    # the summary is the change vs the previous game: attack = MID + FWD of g3A against g2A
    attack = len(GROUPS)
    assert actual.loc[("g3A", "A"), f"_pv_{attack}"] == pytest.approx(1.0)
    projected = pv.game_table(levels, "projected").set_index(["game_id", "team"])
    assert (
        projected.loc[("g3A", "A"), f"_pv_{attack}"] == 0
    )  # its lineup is the previous game's
    # the projected change is the previous lineup against the same reference
    assert projected.loc[("g3A", "A"), f"_pv_{fwd}"] == pytest.approx(
        6.5 - (0 + 5.5 + 6.5) / 3
    )


def test_the_recent_window_is_bounded(players):
    levels = pv.team_game_levels(pv.appearances(players))
    fwd = LINEUP.changes[GROUPS.index("FWD")]
    short = pv.game_table(levels, "actual", recent=1).set_index(["game_id", "team"])
    assert short.loc[("g3A", "A"), f"_pv_{fwd}"] == pytest.approx(
        7.5 - 6.5
    )  # only the previous lineup


@pytest.mark.parametrize("mode", pv.MODES)
def test_a_games_row_ignores_the_game_and_everything_after_it(players, mode):
    full = pv.game_table(pv.team_game_levels(pv.appearances(players)), mode).set_index(
        ["game_id", "team"]
    )
    target = ("g2A", "A")
    # nothing after the game: drop its later games, and the row is the same
    before = players[~players.game_id.isin(["g3A", "g3B"])]
    cut = pv.game_table(pv.team_game_levels(pv.appearances(before)), mode).set_index(
        ["game_id", "team"]
    )
    pd.testing.assert_series_equal(cut.loc[target], full.loc[target])
    # nothing of the game itself: its own prices (and the results they would reflect) do not enter
    changed = players.copy()
    changed.loc[changed.game_id.isin(["g2A", "g2B"]), "price"] += 5.0
    other = pv.game_table(pv.team_game_levels(pv.appearances(changed)), mode).set_index(
        ["game_id", "team"]
    )
    pd.testing.assert_series_equal(other.loc[target], full.loc[target])
    if mode == "projected":
        # the minutes the game's players played are not used either
        slow = players.copy()
        slow.loc[slow.game_id == "g2A", "minutes"] = 20
        again = pv.game_table(
            pv.team_game_levels(pv.appearances(slow)), mode
        ).set_index(["game_id", "team"])
        pd.testing.assert_series_equal(again.loc[target], full.loc[target])


@pytest.mark.parametrize("mode, sees", [("actual", "g2A"), ("projected", "g3A")])
def test_a_games_price_reaches_later_rows_only(players, mode, sees):
    """A price enters the next game's actual lineup, and the projected one two games on (the projected
    lineup is the previous game's, valued at the prices before it: nothing from a gameweek in which
    both games may be played)."""
    full = pv.game_table(pv.team_game_levels(pv.appearances(players)), mode).set_index(
        ["game_id", "team"]
    )
    changed = players.copy()
    changed.loc[changed.game_id.isin(["g1A", "g1B"]), "price"] += 5.0
    other = pv.game_table(pv.team_game_levels(pv.appearances(changed)), mode).set_index(
        ["game_id", "team"]
    )
    assert np.allclose(
        other.loc[("g1A", "A")], full.loc[("g1A", "A")]
    )  # not the game's own row
    if mode == "projected":
        assert np.allclose(
            other.loc[("g2A", "A")], full.loc[("g2A", "A")]
        )  # nor the next one's
    assert not np.allclose(other.loc[(sees, "A")], full.loc[(sees, "A")])


def test_a_new_signing_is_at_replacement_until_he_has_a_price(players):
    extra = pd.DataFrame(
        [appearance("g2A", "A", "NEW", "FWD", 60, 9.0, "2025-08-12T14:00:00Z")]
    )
    app = pv.appearances(pd.concat([players, extra], ignore_index=True))
    new = app[app.player_id == "NEW"].iloc[0]
    assert new.value == 0 and new.weighted == 0 and np.isnan(new.lag_price)


def test_levels_cover_every_team_game_and_the_report_counts_the_rest(players):
    tables = pv.build(players)
    assert (
        len(tables["levels"]) == 8
        and len(tables["projected"]) == len(tables["actual"]) == 6
    )
    report = pv.evaluate(tables["levels"], tables["projected"], tables["actual"])
    assert (
        report["team_games"] == 8
        and report["rows"] == 6
        and report["share_with_row"] == 0.75
    )
    assert set(report) >= {f"{g}_corr" for g in GROUPS} and set(report) >= {
        f"{g}_mad" for g in GROUPS
    }


def test_the_tables_are_written_where_the_wager_model_reads_them(players, tmp_path):
    from runitback.wager.models.transformer.data import lineup_columns

    report = pv.write(pv.build(players), tmp_path / "pv")
    assert report["rows"] == 6
    for name in ("pv.parquet", "pv_actual.parquet", "levels.parquet"):
        assert (tmp_path / "pv" / name).exists()
    table = pd.read_parquet(tmp_path / "pv" / "pv.parquet")
    # the columns the pvc lineup set asks for are all there, keyed by game and team
    assert set(lineup_columns("pvc", LINEUP)[:-1]) <= set(table) and {
        "game_id",
        "team",
    } <= set(table)
    assert table[LINEUP.columns].dtypes.eq("float32").all()


def test_unknown_mode_is_refused(players):
    with pytest.raises(ValueError, match="mode"):
        pv.game_table(pv.team_game_levels(pv.appearances(players)), "oracle")


def test_the_layout_adds_up():
    assert LINEUP.width("pv") == 6 and LINEUP.width("pvc") == 10
    assert LINEUP.changes == (6, 7, 8, 9) and len(LINEUP.total_sign) == len(GROUPS)
    assert LINEUP.total_sign == (
        -1.0,
        -1.0,
        1.0,
        1.0,
    )  # goalkeeper, defenders prevent; midfield, attack score
    assert {m for _, g in LINEUP.summaries for m in g} == set(GROUPS)
