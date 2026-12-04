import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from runitback.wager.models.transformer.fit import transformer_config
from runitback.wager.models.transformer.model import PairHead

ROOT = Path(__file__).resolve().parents[2]


def swap_script():
    spec = importlib.util.spec_from_file_location(
        "epl_lineup_swap", ROOT / "scripts" / "epl_lineup_swap.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return module


swap = swap_script()


def head(out_dim, **kwargs):
    """A head with one total-signed (-1) additive term on a context column of the team and one of the opponent."""
    return PairHead(
        in_dim=4, context_dim=4, out_dim=out_dim, additive_pairs=((0, 2),), additive_total_sign=(-1.0,),
        additive_kind=(1,), mask_context=(0, 2), **kwargs,
    )  # fmt: skip


def outputs(model, bump):
    """The head's outputs for a context whose team column is raised by ``bump``."""
    torch.manual_seed(0)
    team, opp = torch.randn(3, 4), torch.randn(3, 4)
    context = torch.zeros(3, 4)
    context[:, 0] += bump
    return model(team, opp, context).detach()


def test_a_total_term_goes_to_the_second_output_as_before_unless_told_otherwise():
    model = head(2)
    low, high = outputs(model, 0.0), outputs(model, 5.0)
    assert (high[:, 0] > low[:, 0]).all()  # a better lineup raises the margin
    assert (
        high[:, 1] < low[:, 1]
    ).all()  # and the sign -1 total term moves output 1: the legacy behavior


def test_a_margin_only_distribution_gets_no_total_term():
    """Its second output is the margin's log-scale: a total-signed term there would narrow the margin
    distribution, make draws likelier and, for a defender, lower the win probability."""
    model = head(2, total_output=-1)
    low, high = outputs(model, 0.0), outputs(model, 5.0)
    assert (high[:, 0] > low[:, 0]).all()
    assert torch.equal(high[:, 1], low[:, 1])


def test_a_distribution_with_a_total_sends_it_to_the_totals_location():
    model = head(4, total_output=2)
    low, high = outputs(model, 0.0), outputs(model, 5.0)
    assert (high[:, 0] > low[:, 0]).all() and (high[:, 2] < low[:, 2]).all()
    assert torch.equal(high[:, 1], low[:, 1]) and torch.equal(
        high[:, 3], low[:, 3]
    )  # the log-scales


def test_the_config_routes_the_total_term_for_distribution_models(toy_sport):
    assert (
        "total_output" not in transformer_config("toy")["head"]
    )  # not a distribution: as before
    assert (
        transformer_config("toy", distribution=True, total_weight=0.0)["head"][
            "total_output"
        ]
        == -1
    )  # margin only
    assert (
        transformer_config("toy", distribution=True, total_weight=1.0)["head"][
            "total_output"
        ]
        == 2
    )


def test_monotone_win_probability_in_the_lineup_for_a_distribution_model():
    """A better keeper or defender can only help: more of the margin distribution is above 0."""
    from runitback.wager.models.lightning import ScoreDistribution

    dist = ScoreDistribution(-10, 10, symmetric=True)
    base = outputs(head(2, total_output=-1), 0.0)
    better = outputs(head(2, total_output=-1), 5.0)
    wins = []
    for out in (base, better):
        prob = dist.log_prob(out[:, 0], out[:, 1]).exp()
        wins.append(prob[:, dist.values > 0].sum(1))
    assert (wins[1] > wins[0]).all()


# ------------------------------------------------------------------------------ the swap script
def lineup_rows():
    return pd.DataFrame(
        {"position": ["GKP", "DEF", "DEF", "MID", "FWD"], "minutes": [90, 90, 30, 90, 60],
         "value": [1.0, 2.0, 9.0, 4.0, 6.0], "share": [1.0, 1.0, 1 / 3, 1.0, 2 / 3]}
    )  # fmt: skip


REFS = {
    "DEF": {"best": 5.0, "worst": 0.5, "replacement": 0.0},
    "FWD": {"best": 9.0, "worst": 1.0, "replacement": 0.0},
}


def test_the_starter_is_the_player_with_the_most_minutes_and_keeps_his_share():
    rows = lineup_rows()
    # the defender with 90 minutes (value 2.0), not the one with value 9.0 who played 30
    assert swap.swap_delta(rows, "DEF", "best", REFS) == pytest.approx(5.0 - 2.0)
    assert swap.swap_delta(rows, "DEF", "replacement", REFS) == pytest.approx(-2.0)
    # a forward on for two thirds of the match: the change is scaled by his share
    assert swap.swap_delta(rows, "FWD", "worst", REFS) == pytest.approx(
        (1.0 - 6.0) * 2 / 3
    )
    assert (
        swap.swap_delta(rows, "GKP", "best", REFS) is None
    )  # no reference for the group
    assert (
        swap.swap_delta(
            rows[rows.position != "MID"],
            "MID",
            "best",
            {"MID": {"best": 1, "worst": 0, "replacement": 0}},
        )
        is None
    )


def test_the_change_enters_the_level_the_summary_and_the_change_columns():
    from runitback.wager.epl.lineup import GROUPS, LINEUP

    fwd = GROUPS.index("FWD")
    actual = swap.pv_delta(2.0, "FWD", "actual")
    assert actual[fwd] == 2.0 and actual[LINEUP.changes[fwd]] == 2.0
    attack = len(GROUPS) + [name for name, _ in LINEUP.summaries].index("attack")
    assert (
        actual[attack] == 2.0 and actual[attack + 1] == 0
    )  # the attack summary, not the defense one
    assert actual.sum() == 6.0
    # a projected lineup is the previous game's: it has no change since it
    projected = swap.pv_delta(2.0, "FWD", "projected")
    assert projected[attack] == 0 and projected.sum() == 4.0
    assert len(actual) == LINEUP.width("pvc")


def test_regulars_are_valued_at_their_last_price_before_the_season():
    rows = []
    for player, position, price, minutes in [("a", "DEF", 6.0, 2000), ("b", "DEF", 4.5, 1600), ("c", "DEF", 9.0, 300),
                                             ("d", "DEF", 8.0, 2000), ("k", "GKP", 5.0, 1700)]:  # fmt: skip
        rows.append({"season": 2024, "game_id": f"g{player}", "player_id": player, "position": position, "price": price,
                     "minutes": minutes, "kickoff_time": "2024-08-01T00:00:00Z"})  # fmt: skip
    rows.append({"season": 2026, "game_id": "later", "player_id": "a", "position": "DEF", "price": 14.0, "minutes": 90,
                 "kickoff_time": "2026-08-01T00:00:00Z"})  # fmt: skip
    refs = swap.regulars(pd.DataFrame(rows), 2026, 1500.0)
    # d (8.0) is the best regular, b (4.5) the worst; c has too few minutes; nothing from 2026 is used
    assert refs["DEF"] == {"best": 8.0 - 4.0, "worst": 4.5 - 4.0, "replacement": 0.0}
    assert refs["GKP"]["best"] == refs["GKP"]["worst"] == 1.0


def test_the_summary_passes_a_position_only_when_every_game_moved_the_right_way():
    rows = []
    for i in range(6):
        rows.append({"game_id": f"g{i}", "date": i, "group": "FWD", "kind": "best", "d_value": 2.0, "d_margin": 0.1,
                     "d_win": 0.02, "d_draw": 0.0})  # fmt: skip
        rows.append({"game_id": f"g{i}", "date": i, "group": "DEF", "kind": "best", "d_value": 2.0, "d_margin": 0.1,
                     "d_win": -0.01 if i == 0 else 0.02, "d_draw": 0.0})  # fmt: skip
    rows.append({"game_id": "tiny", "date": 7, "group": "MID", "kind": "worst", "d_value": 0.01, "d_margin": -0.5,
                 "d_win": -0.5, "d_draw": 0.0})  # moved too little to be scored for direction  # fmt: skip
    text = swap.summarize(pd.DataFrame(rows))
    assert "| FWD | best |" in text and "NOT every position" in text
    fwd = next(line for line in text.splitlines() if line.startswith("| FWD"))
    dfn = next(line for line in text.splitlines() if line.startswith("| DEF"))
    assert fwd.endswith("| yes |") and dfn.endswith("| NO |")
    assert "1 of 3 position/change rows pass" in text
