"""Code hashes whose backtests are the same as an older code's.

A change to hashed source (:func:`runitback.wager.web.build.code_hash`) gives
every sport new backtest keys, even when it changes the results of only
some sports. Mapping a sport's new hash to the old one here lets a build
reuse the seasons stored under the old keys (and store them again under
the new ones) instead of backtesting them again.

The map is keyed by the new hash, so it applies only to exactly that
source: any later change to hashed code makes it inert. This module is
under ``web/`` and so not hashed itself. Add an entry only when the
change leaves that sport's walk-forward results identical.
"""

from __future__ import annotations

EQUIVALENT_CODE: dict[str, tuple[str, ...]] = {
    # Main plus the ``epl`` sport and its three-outcome (draws) mode (GameSchema.draws; core/metrics.py,
    # core/evaluation.calibrate, core/predictor.py, backtest.py, experiments.py, tune.py and staking.py's
    # 1X2 market), EloParams' football rule (models/baselines.py), cold start (Sport.cold_start, the
    # transformer's drop_older_than / eff2 / draws market tokens, TransformerModel's distribution
    # ranges, rps_weight, experiments' `family`, PairHead's `total_output`: None keeps the old routing)
    # and the Elo tokens' use of Sport.elo. Every new branch is off for a schema without draws, for
    # EloParams' defaults and for a Sport without cold_start, so the two-outcome sports' walk-forward
    # results are unchanged (tests/wager/test_outcome_identity.py pins them). Each maps to its code at
    # origin/main and at b05ad80, the last Train predictions run (2026-12-02). The nhl and mlb entries
    # map to origin/main only: main changed their results after b05ad80. Regenerate with
    # scripts/equivalent_code.py after any later change to hashed code.
    # nfl
    "8555b661dcdec5e1831217e36ee1b6f62c38580bb8fae737b889de10d22f0e42": (
        "3e8b80d26be776020101e7b33fc62a7a8570af855ce663773e6ec76c60aff2e6",
        "c22561d1d057952ff7adc2346a520979b3afd2a3b0c8018f291c2821a06cb016",
    ),
    # cfb
    "175f0113b5fd507a5ad7244652ce7646080ea84e63ce6f3888d7f4416ebb5267": (
        "1c6e83efc64886c7d8bcc41fe0eea875fc3cfc647b96414533e0dbee526b662f",
        "a2cb672926fd469d28be52bfbfe3c09c4ce1a3ad32a2738573726c4b44e4ce04",
    ),
    # nba
    "b3ebcac61caa77d9c48d66766a8042c8832da1f5ae1a627d62035d01c905cb12": (
        "77645fa567210ba8ccf44bf38e2055eb6d0da3aeec6e517763cd73eb659e6f56",
        "d0ec336e3950ecf2ef5dba9c8ef2b9b7b28f9948f044aa080f9d77fd330a8885",
    ),
    # cbb
    "cf39646c9acb8fa2b17355d71e068b115ed92cb7b1ce976301ccaed614f161ab": (
        "380e0ded0c9200e147a97023f620c92f6144dc915db366041e508b9bb3565191",
        "2a94d610fc76f144ecddc4275ba29a4db6ce988ab4f126830707e5f15d5a09a0",
    ),
    # wcbb
    "be6fe60970bba8b379fb2100980c6f474e03a6e9c07a301b70aff261e6b9d3e1": (
        "96102e8cc05b11eab8922b16917f6836903f6a53b13cfa3a090d89945f6910cb",
        "4d8e4e67f2480d89f64921ce2335256c56b18e8e5930aeeb426c9ef652d4fd82",
    ),
    # wnba
    "fe6f68c0c76e605045bcd4f11950363aa5ef16a2ddef47341f2965a511074c20": (
        "1df56a58ccabd746ef77784f8cb3984a700b494b64231e6645321a7519073f81",
        "c0b91bb1b825ab43b290bf7604e24bbcb634ef245dcadec18429a2f09bcdd13f",
    ),
    # nhl
    "e67e530a6afa601d7d58fc3ebf735a86790f625dd9ff5f861dc7e6c5e8c94bdc": (
        "eea07a8f9e6ac028f7f0bd6b7498840a3e349545ca0f2c988c293b9c0985b96e",
    ),
    # mlb
    "5dd08db64b4ec057d3290249d79b653f6cd297b9720669e5ace3f26808111173": (
        "daff4c578d9c17031d675b3df7a5bc3eb23ed81d2d64225fce6991ccad0c3d66",
    ),
}
