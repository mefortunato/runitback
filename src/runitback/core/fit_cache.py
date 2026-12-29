"""An on-disk cache of weekly player-value fits (:func:`runitback.core.player_values.fit_apm`).

Set ``RUNITBACK_FIT_CACHE`` to a directory to use it (unset: every fit is computed). One file per fit,
``<settings>-<cut-off>-<data>.parquet``
(``.partial.parquet``: fit before the data had reached the cut-off):

- **settings**: the :class:`~runitback.core.player_values.APMConfig` (and any values its ``controls``
  closes over), the fit's season, and the source of the fitter and of the module that defines
  ``controls`` (a sport's ``player_values.py``, with its constants);
- **data**: every column of the events with ``t < before`` in the fit's window, and each one's players
  and their groups.

A fit is taken from the cache only when both match, so a corrected game, a revised position, a changed
constant or a changed fitter all mean a refit, and later games do not. (Library versions are not part
of the key: they can change a fit by rounding only.)

``RUNITBACK_FIT_CACHE_STALE=1`` also takes a fit whose settings and cut-off match but whose data does
not, with a warning (the newest such file; never a partial one, which lacks part of its week). It is for the site refresh of a sport whose full refit does
not fit in a run; experiments and training leave it unset.
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["cache_dir", "load", "save", "settings_key", "data_key"]

log = logging.getLogger(__name__)

_MIX = np.uint64(0x9E3779B97F4A7C15)


def cache_dir() -> Path | None:
    d = os.environ.get("RUNITBACK_FIT_CACHE")
    return Path(d) if d else None


@lru_cache
def _source(path: str) -> bytes:
    return Path(path).read_bytes()


def settings_key(cfg, season: int) -> str:
    fields = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.name != "controls"}
    closed = [c.cell_contents for c in getattr(cfg.controls, "__closure__", None) or ()]
    h = hashlib.sha256(_source(str(Path(__file__).parent / "player_values.py")))
    h.update(_source(cfg.controls.__code__.co_filename))
    h.update(repr((sorted(fields.items()), closed, int(season))).encode())
    return h.hexdigest()[:16]


def _sides_signature(events, cfg) -> np.ndarray:
    """One 64-bit number per event for who is on the field (player id and group, by side and slot)."""
    pid = pd.util.hash_array(np.asarray(events.ids).astype(str).astype(object))
    player = pid * _MIX + events.group.astype(np.int64).astype(np.uint64)
    out = np.zeros(len(events.frame), dtype=np.uint64)
    for side, _ in cfg.sides:
        codes = events.sides[side]
        for j in range(codes.shape[1]):
            c = codes[:, j]
            v = np.where(c >= 0, player[np.maximum(c, 0)], np.uint64(0))
            out = out * _MIX + v
    return out


def signatures(events, cfg) -> tuple[np.ndarray, np.ndarray]:
    """(frame, sides) signatures, one value per event, memoized on ``events``."""
    if "frame" not in events.memo:
        events.memo["frame"] = pd.util.hash_pandas_object(events.frame, index=False).to_numpy()
    sides = tuple(s for s, _ in cfg.sides)
    if sides not in events.memo:
        events.memo[sides] = _sides_signature(events, cfg)
    return events.memo["frame"], events.memo[sides]


def data_key(events, cfg, sel: np.ndarray) -> str:
    h = hashlib.sha256(repr(list(events.frame.columns)).encode())
    for s in signatures(events, cfg):
        h.update(np.ascontiguousarray(s[sel]).tobytes())
    return h.hexdigest()[:16]


def load(root: Path, settings: str, before: int, data: str) -> pd.DataFrame | None:
    path = root / f"{settings}-{before}-{data}.parquet"
    if not path.exists():
        path = root / f"{settings}-{before}-{data}.partial.parquet"
    if not path.exists():
        if os.environ.get("RUNITBACK_FIT_CACHE_STALE") != "1":
            return None
        old = sorted((p for p in root.glob(f"{settings}-{before}-*.parquet") if ".partial." not in p.name),
                     key=lambda p: p.stat().st_mtime)
        if not old:
            return None
        path = old[-1]
        log.warning("fit before %s: the data changed since it was cached; using the cached fit", before)
    path.touch()          # marks the entry as used: publishing keeps only those (scripts/ci/release.sh)
    return pd.read_parquet(path)


def save(root: Path, settings: str, before: int, data: str, fit: pd.DataFrame, partial: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f".{uuid.uuid4().hex}.tmp"
    fit.to_parquet(tmp, index=False)
    tmp.replace(root / f"{settings}-{before}-{data}{'.partial' if partial else ''}.parquet")
