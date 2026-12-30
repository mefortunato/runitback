"""The exact weekly solver agrees with LSQR run to convergence (runitback.core.exact_values)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from runitback.core.exact_values import fit_weekly_exact
from runitback.core.player_values import Events, fit_weekly
from runitback.nba.player_values import _controls, apm_config


def events(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    season = np.sort(rng.integers(2019, 2025, n))
    frame = pd.DataFrame({"t": season * 100 + rng.integers(1, 9, n), "season": season,
                          "off_home": rng.integers(0, 2, n), "start": rng.integers(0, 4, n),
                          "points": rng.integers(0, 4, n).astype(float),
                          "minutes": rng.uniform(0.1, 2.0, n)}).sort_values("t").reset_index(drop=True)
    sides = {s: rng.integers(-1, 30, (n, 3)).astype(np.int32) for s in ("off", "def")}
    group = (np.arange(30) % 3).astype(np.int32)
    group[29] = -1                                  # unknown: ignored
    return Events(frame, sides, np.arange(100, 130), group)


@pytest.mark.parametrize("weighted", [False, True])
def test_exact_matches_a_converged_lsqr(weighted):
    cfg = replace(apm_config(lam=20.0, window=2, decay=0.6, min_poss=80), groups=("G", "F", "C"),
                  group_scale={"G": 2.0}, atol=1e-13, btol=1e-13, iter_lim=20000, controls=_controls)
    if weighted:
        cfg = replace(cfg, weight="minutes", count_weight=True)
    ev = events()
    weeks = [202101, 202104, 202105, 202302, 202408, 202501]
    want = fit_weekly(ev, cfg, weeks, lambda t: t // 100)
    got = fit_weekly_exact(ev, cfg, weeks, lambda t: t // 100)
    for w, g in zip(want, got):
        assert len(w)
        pd.testing.assert_frame_equal(w.drop(columns="value"), g.drop(columns="value"))
        np.testing.assert_allclose(g.value, w.value, atol=1e-7)


@pytest.mark.parametrize("tol", [1e-6, 1e-3])
def test_stopped_cg_matches_an_early_stopped_lsqr(tol):
    cfg = replace(apm_config(lam=20.0, window=2, decay=0.6, min_poss=80), groups=("G", "F", "C"),
                  atol=tol, btol=tol, iter_lim=1000, controls=_controls, weight="minutes", count_weight=True)
    ev = events()
    weeks = [202105, 202302, 202501]
    want = fit_weekly(ev, cfg, weeks, lambda t: t // 100)
    got = fit_weekly_exact(ev, cfg, weeks, lambda t: t // 100, stop="lsqr")
    for w, g in zip(want, got):
        np.testing.assert_allclose(g.value, w.value, atol=1e-8)
