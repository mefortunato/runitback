"""The weekly-fit cache (runitback.core.fit_cache): a cached fit equals a fresh one, and anything a fit
reads changes its key."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from joblib.externals.loky import get_reusable_executor

from runitback.cfb.player_values import controls as cfb_controls
from runitback.core import player_values as core
from runitback.core.player_values import APMConfig, Events, fit_apm, fit_weekly
from runitback.nba.player_values import _controls

def controls(scale):
    def build(df):
        return sp.csr_matrix(np.column_stack([np.full(len(df), scale), df.home.to_numpy(dtype=float)]))
    return build


CFG = APMConfig(groups=("A", "B"), target="y", controls=controls(1.0), min_events=20, lam=10.0, window=2)
BEFORE, SEASON = 202401, 2024


def events(n=600, seed=0, order=None, extra_player=False):
    rng = np.random.default_rng(seed)
    season = np.repeat([2022, 2023, 2024], n // 3)
    frame = pd.DataFrame({"t": season * 100 + np.tile(np.repeat([1, 2], n // 6), 3), "season": season,
                          "home": rng.integers(0, 2, n), "y": rng.normal(size=n),
                          "off_home": rng.integers(0, 2, n), "start": rng.integers(0, 3, n)})
    ids = np.array([f"p{i:02d}" for i in range(12 + extra_player)])
    sides = {s: rng.integers(0, 12, (n, 2)).astype(np.int32) for s in ("off", "def")}
    return Events(frame, sides, ids, (np.arange(len(ids)) % 2).astype(np.int32))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNITBACK_FIT_CACHE", str(tmp_path))
    # joblib reuses its workers, which keep the environment (an earlier test's cache) they started with
    get_reusable_executor().shutdown(wait=True)
    calls = []
    real = core.lsqr

    def counting(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(core, "lsqr", counting)
    return calls


def fit(ev, cfg=CFG, before=BEFORE, season=SEASON):
    return fit_apm(ev, cfg, before, season)


def test_a_cached_fit_is_the_fresh_one(cache, monkeypatch):
    first = fit(events())
    again = fit(events())
    assert len(cache) == 1
    pd.testing.assert_frame_equal(first, again)
    monkeypatch.delenv("RUNITBACK_FIT_CACHE")
    pd.testing.assert_frame_equal(first, fit(events()))


def test_later_events_and_new_players_keep_the_key(cache):
    ev = events(extra_player=True)
    fit(ev)
    later = ev.frame.t >= BEFORE
    ev2 = events(extra_player=True)          # a new Events: nothing memoized
    ev2.frame.loc[later, "y"] += 5.0
    ev2.sides["off"][later.to_numpy(), 0] = 12
    fit(ev2)
    assert len(cache) == 1


def change(what):
    ev, cfg = events(), CFG
    if what == "target":
        ev.frame.loc[3, "y"] += 1.0
    elif what == "control":
        ev.frame.loc[3, "home"] ^= 1
    elif what == "player on the field":
        ev.sides["def"][3, 0] = (ev.sides["def"][3, 0] + 1) % 12
    elif what == "position":
        ev.group[0] ^= 1
    elif what == "setting":
        cfg = replace(CFG, lam=11.0)
    elif what == "controls argument":
        cfg = replace(CFG, controls=controls(2.0))
    return ev, cfg


@pytest.mark.parametrize("what", ["target", "control", "player on the field", "position", "setting",
                                  "controls argument"])
def test_anything_the_fit_reads_changes_the_key(cache, what):
    fit(events())
    ev, cfg = change(what)
    fit(ev, cfg)
    assert len(cache) == 2


def test_fit_weekly_in_parallel_fills_and_reads_the_cache(cache, tmp_path):
    weeks = [202302, 202401, 202402]
    cfg = replace(CFG, controls=_controls)        # a sport's: importable by the worker processes
    first = fit_weekly(events(), cfg, weeks, lambda t: t // 100, jobs=2)
    assert len(list(tmp_path.glob("*.parquet"))) == 3
    for a, b in zip(first, fit_weekly(events(), cfg, weeks, lambda t: t // 100, jobs=1)):
        pd.testing.assert_frame_equal(a, b)
    assert not cache                                      # nothing fit in this process


def test_fit_weekly_in_parallel_takes_controls_built_as_a_closure(cache, tmp_path):
    """College football's: the workers receive the function by value, without its file name."""
    def frame():
        ev = events()
        ev.frame = ev.frame.assign(down=1, distance=10, ytg=50, score_diff=0, kind=0, def_fbs=1,
                                   dkey=ev.frame.season)
        return ev

    weeks = [202302, 202401]
    cfg = replace(CFG, controls=cfb_controls(1.0))
    first = fit_weekly(frame(), cfg, weeks, lambda t: t // 100, jobs=2)
    assert len(list(tmp_path.glob("*.parquet"))) == 2
    for a, b in zip(first, fit_weekly(frame(), cfg, weeks, lambda t: t // 100, jobs=1)):
        pd.testing.assert_frame_equal(a, b)
    assert not cache                                      # the serial run read the workers' entries
