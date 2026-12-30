"""The weekly adjusted plus-minus of :mod:`runitback.core.player_values`, solved exactly.

:func:`~runitback.core.player_values.fit_apm` builds each week's design matrix and runs LSQR on it,
which stops at its tolerance. :func:`fit_weekly_exact` solves the same ridge regression by its normal
equations: every player has a column, the weighted cross-products are kept per season and each week
adds only its new events. A fit then merges the players under ``min_events`` into their replacement
columns (a change of basis of the sums) and solves a dense system.

Same objective, so same solution up to rounding; the values differ from ``fit_apm``'s by as much as
LSQR stops short. With ``stop="lsqr"`` the system is instead solved by conjugate gradients stopped where
LSQR would stop (:func:`_cg_as_lsqr`): the same iterates as LSQR's in exact arithmetic, so ``fit_apm``'s
values without going back to the events.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

from .player_values import APMConfig, Events

__all__ = ["fit_weekly_exact"]


def _cg_as_lsqr(A: np.ndarray, b: np.ndarray, bnorm2: float, atol: float, btol: float, iter_lim: int
                ) -> np.ndarray:
    """Conjugate gradients on the (damped) normal equations ``A x = b`` from 0, stopped by LSQR's two
    tests. ``bnorm2`` is the squared norm of the least-squares right-hand side. LSQR's estimate of the
    design's norm is the root of the trace of the Lanczos tridiagonal, which CG's coefficients give."""
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = float(r @ r)
    rnorm2 = bnorm2                      # squared norm of the (damped) least-squares residual
    trace = 0.0
    prev = None                          # the last step's (alpha, beta)
    for _ in range(iter_lim):
        if rr == 0:
            break
        Ap = A @ p
        alpha = rr / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rnorm2 -= alpha * rr
        rr_new = float(r @ r)
        beta = rr_new / rr
        trace += 1 / alpha + (prev[1] / prev[0] if prev else 0.0)
        rnorm = np.sqrt(max(rnorm2, 0.0))
        anorm = np.sqrt(trace)
        if np.sqrt(rr_new) <= atol * anorm * rnorm:
            break
        if rnorm <= btol * np.sqrt(bnorm2) + atol * anorm * np.linalg.norm(x):
            break
        p = r + beta * p
        rr, prev = rr_new, (alpha, beta)
    return x


class _Sums:
    """One season's sums over its events so far (event weights without the recency decay)."""

    def __init__(self, n: int, sides: int, ids: int):
        self.G = sp.csr_matrix((n, n))           # X' W X
        self.h = np.zeros(n)                     # X' W y
        self.u = np.zeros(n)                     # X' W 1
        self.sy = self.syy = self.sw = 0.0
        self.cnt = np.zeros((sides, ids))        # each player's events (or weight) on each side


def fit_weekly_exact(events: Events, cfg: APMConfig, befores: Sequence[int], season_of: Callable[[int], int],
                     stop: str = "exact") -> list[pd.DataFrame]:
    """As :func:`~runitback.core.player_values.fit_weekly` (same arguments and tables), solved exactly.
    ``befores`` may be in any order. ``stop``: ``"exact"``, or ``"lsqr"`` to stop where LSQR would."""
    fr = events.frame
    n_ids, G, S = len(events.ids), len(cfg.groups), len(cfg.sides)
    groups = np.array(cfg.groups)
    scale = np.array([cfg.group_scale.get(g, 1.0) for g in cfg.groups])
    known = events.group >= 0
    # the control columns once, for every event: a fit's absent seasons (or venues, ...) are then
    # all-zero columns, which the ridge leaves at 0
    controls = cfg.controls(fr).tocsr()
    n_players = S * n_ids
    n = n_players + controls.shape[1]
    t = fr.t.to_numpy()
    seasons = fr.season.to_numpy()
    y = fr[cfg.target].to_numpy(dtype=float)
    if cfg.target_clip is not None:
        y = np.clip(y, -cfg.target_clip, cfg.target_clip)
    weight = fr[cfg.weight].to_numpy(dtype=float) if cfg.weight is not None else np.ones(len(fr))

    cuts = np.sort(np.unique(np.asarray(befores)))
    step = np.searchsorted(cuts, t, side="right")        # the first cut whose fit reads the event
    order = np.lexsort((seasons, step))
    starts = np.flatnonzero(np.r_[True, (np.diff(step[order]) != 0) | (np.diff(seasons[order]) != 0)])
    chunks: dict[int, list[np.ndarray]] = {}
    for rows in np.split(order, starts[1:]):
        chunks.setdefault(int(step[rows[0]]), []).append(rows)

    sums: dict[int, _Sums] = {}
    fits = {}
    for i, before in enumerate(cuts):
        for rows in chunks.get(i, []):
            s = int(seasons[rows[0]])
            acc = sums.get(s) or sums.setdefault(s, _Sums(n, S, n_ids))
            w = weight[rows]
            blocks = []
            for k, (side, _) in enumerate(cfg.sides):
                codes = events.sides[side][rows]
                valid = codes >= 0
                valid &= known[np.where(valid, codes, 0)]
                r, c = np.nonzero(valid)
                ids = codes[r, c]
                blocks.append(sp.csr_matrix((np.ones(len(r)), (r, ids)), shape=(len(rows), n_ids)))
                acc.cnt[k] += np.bincount(ids, weights=w[r] if cfg.count_weight else None, minlength=n_ids)
            X = sp.hstack([*blocks, controls[rows]]).tocsr()
            WX = sp.diags(w) @ X
            acc.G = acc.G + (X.T @ WX).tocsr()
            acc.h += WX.T @ y[rows]
            acc.u += np.asarray(WX.sum(0)).ravel()
            acc.sy += float(w @ y[rows])
            acc.syy += float(w @ (y[rows] * y[rows]))
            acc.sw += float(w.sum())

        season = season_of(int(before))
        window = [s for s in sorted(sums) if season - cfg.window <= s]
        decay = {s: cfg.decay ** (season - s) for s in window}
        cnt = sum((sums[s].cnt for s in window), np.zeros((S, n_ids)))
        # full columns -> the fit's: each side's own players, then its replacement columns, then controls
        tabs, col_scale, rows_, cols_, vals_, signs = [], [], [], [], [], {}
        offset = 0
        for k, (side, sign) in enumerate(cfg.sides):
            own = (cnt[k] >= cfg.min_events) & known
            n_own = int(own.sum())
            col_of = n_own + np.maximum(events.group, 0)
            col_of[own] = np.arange(n_own)
            side_scale = np.concatenate([scale[events.group[own]], scale])
            who = np.flatnonzero(known)
            rows_.append(k * n_ids + who)
            cols_.append(offset + col_of[who])
            vals_.append(side_scale[col_of[who]])
            col_scale.append(side_scale)
            tabs.append(pd.DataFrame({"side": side, "player_id": events.ids[own],
                                      "group": groups[events.group[own]],
                                      "events": cnt[k][own] if cfg.count_weight else cnt[k][own].astype(np.int64),
                                      "_col": offset + np.arange(n_own),
                                      "_repl": offset + n_own + events.group[own]}))
            signs[side] = sign
            offset += n_own + G
        rows_.append(np.arange(n_players, n))
        cols_.append(offset + np.arange(controls.shape[1]))
        vals_.append(np.ones(controls.shape[1]))
        M = sp.csr_matrix((np.concatenate(vals_), (np.concatenate(rows_), np.concatenate(cols_))),
                          shape=(n, offset + controls.shape[1]))
        gram = sum((sums[s].G * decay[s] for s in window), sp.csr_matrix((n, n)))
        h = sum((sums[s].h * decay[s] for s in window), np.zeros(n))
        u = sum((sums[s].u * decay[s] for s in window), np.zeros(n))
        ybar = sum(sums[s].sy * decay[s] for s in window) / sum(sums[s].sw * decay[s] for s in window)
        A = (M.T @ gram @ M).toarray()
        A[np.diag_indices_from(A)] += cfg.lam
        rhs = M.T @ (h - ybar * u)
        if stop == "lsqr":
            bnorm2 = sum((sums[s].syy - 2 * ybar * sums[s].sy + ybar ** 2 * sums[s].sw) * decay[s] for s in window)
            b = _cg_as_lsqr(A, rhs, bnorm2, cfg.atol, cfg.btol, cfg.iter_lim)
        else:
            b = scipy.linalg.solve(A, rhs, assume_a="pos", overwrite_a=True)
        b = b[:offset] * np.concatenate(col_scale)
        tab = pd.concat(tabs, ignore_index=True)
        d = b[tab._col.to_numpy()] - b[tab._repl.to_numpy()]
        tab["value"] = d * tab.side.map(signs).to_numpy(dtype=float)
        fits[int(before)] = tab.drop(columns=["_col", "_repl"])
    return [fits[int(b)] for b in befores]
