"""H6: the NHL swap test's lineup changes (runitback.nhl.player_values.swap_*, backup_goalies)."""
import numpy as np
import pandas as pd
import pytest

from runitback.nhl import player_values as pv

ROWS = [("F", 0, 1), ("F", 1, 2), ("F", 2, 3), ("D", 0, 10), ("D", 1, 11), ("G", 0, 30)]
TOI = {"F": [20.0, 18.0, 16.0], "D": [24.0, 20.0]}
VALS = {("off", 1): 1.2, ("def", 1): 0.3, ("off", 2): 0.6, ("def", 2): 0.1, ("off", 3): 0.0, ("def", 3): 0.0,
        ("off", 10): 0.5, ("def", 10): 0.5, ("off", 11): 0.1, ("def", 11): 0.2,
        ("off", 99): 2.0, ("def", 99): 1.0}
GVALS = {30: 0.004, 31: -0.002}


def test_swap_lineup_kinds():
    assert pv.swap_lineup(ROWS, "F", "out") == [("F", 0, 2), ("F", 1, 3), ("D", 0, 10), ("D", 1, 11), ("G", 0, 30)]
    assert pv.swap_lineup(ROWS, "D", "replacement")[3] == ("D", 0, pv.REPLACEMENT_ID)
    assert pv.swap_lineup(ROWS, "F", "best", ref=99)[0] == ("F", 0, 99)
    assert pv.swap_lineup(ROWS, "F", "best", ref=2) is None            # already in the lineup
    assert pv.swap_lineup(ROWS, "G", "out", backup=31)[-1] == ("G", 0, 31)
    assert pv.swap_lineup(ROWS, "G", "out") is None                    # no backup
    assert pv.swap_lineup(ROWS, "G", "out", backup=30) is None
    assert pv.swap_lineup([r for r in ROWS if r[0] != "D"], "D", "out") is None
    with pytest.raises(ValueError):
        pv.swap_lineup(ROWS, "F", "traded")


def test_swap_delta_moves_levels_summaries_and_changes_together():
    args = (VALS, GVALS, TOI, 40.0)
    out = pv.swap_delta(ROWS, pv.swap_lineup(ROWS, "F", "out"), *args)
    assert out.shape == (len(pv.PV_COLUMNS),)
    n = len(pv.GROUP_COLUMNS)
    # F offense: 1.2*20 + 0.6*18 + 0*16 -> 0.6*20 + 0*18, per 60
    assert out[pv.GROUP_COLUMNS.index("F_OFF")] == pytest.approx((0.6 * 20 - 1.2 * 20 - 0.6 * 18) / 60)
    assert np.allclose(out[:n], out[-n:])                              # changes vs recent = level changes
    assert out[n] == pytest.approx(out[0] + out[1])                    # the offense summary
    g = pv.swap_delta(ROWS, pv.swap_lineup(ROWS, "G", "out", backup=31), *args)
    assert g[pv.GROUP_COLUMNS.index("G")] == pytest.approx((-0.002 - 0.004) * 40) and g[n + 2] == g[4]
    assert np.allclose(g[:4], 0)


def test_swap_refs_regulars_only():
    fit = pd.DataFrame([("off", 1, "F", 2000, 1.0), ("def", 1, "F", 2000, 0.2),
                        ("off", 2, "F", 2000, -0.3), ("def", 2, "F", 2000, -0.1),
                        ("off", 3, "F", 50, 3.0), ("def", 3, "F", 50, 3.0),          # too few minutes
                        ("off", 10, "D", 3000, 0.4), ("def", 10, "D", 3000, 0.4),
                        ("off", 11, "D", 3000, 0.1)],                                 # no defense coefficient
                       columns=["side", "player_id", "group", "toi", "value_60"])
    gfit = pd.DataFrame({"player_id": [30, 31, 32], "shots": [5000, 4000, 100], "value_shot": [0.004, -0.003, 0.01]})
    refs = pv.swap_refs(fit, gfit, 1000, 3000)
    assert refs[("F", "best")] == 1 and refs[("F", "worst")] == 2
    assert refs[("D", "best")] == refs[("D", "worst")] == 10
    assert refs[("G", "best")] == 30 and refs[("G", "worst")] == 31


def test_backup_goalies_are_leak_free():
    starts = [("g1", "2025-10-01", 30), ("g2", "2025-10-03", 30), ("g3", "2025-10-04", 31), ("g4", "2025-10-06", 30),
              ("g5", "2025-10-08", 30)]
    played = pd.DataFrame([dict(game_id=g, game_date=d, team="NYR", player_id=p, group="G", started=True)
                           for g, d, p in starts])
    b = pv.backup_goalies(played)
    assert ("g2", "NYR") not in b            # one goalie so far, and he started the game before
    assert b[("g4", "NYR")] == 30            # the previous starter (31) is not his own backup
    assert b[("g5", "NYR")] == 31            # not the game's own starter (30), who started the night before
