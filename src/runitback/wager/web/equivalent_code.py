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
    # Main plus the puck line scored as a market (GameSchema.market_handicap / market_handicap_odds,
    # runitback.wager.handicap, the Predictor's handicap_prob, the backtest's and experiments' handicap
    # scores). Predictions (pred_margin, win_prob, pred_total, ...) are unchanged for every sport:
    # the NHL's walk-forward results only gain the puck line's columns, which a build computes for
    # stored seasons (handicap.with_handicap), and the other sports' outputs are pinned by
    # tests/wager/test_outcome_identity.py. Each maps to its code at origin/main (840e46a) and to the
    # older codes main already mapped that one to. Regenerate with scripts/equivalent_code.py after any
    # later change to hashed code.
    # nfl
    "4711a3c4a914cd90dd131de084e7af7d97a2cb15293280c317d07e001ee820b4": (
        "8555b661dcdec5e1831217e36ee1b6f62c38580bb8fae737b889de10d22f0e42",
        "3e8b80d26be776020101e7b33fc62a7a8570af855ce663773e6ec76c60aff2e6",
        "c22561d1d057952ff7adc2346a520979b3afd2a3b0c8018f291c2821a06cb016",
    ),
    # cfb
    "0d27e00c73e1f739806ae70f2bd83ac87be77181f9a3ac118b99d1993b8cbfb3": (
        "175f0113b5fd507a5ad7244652ce7646080ea84e63ce6f3888d7f4416ebb5267",
        "1c6e83efc64886c7d8bcc41fe0eea875fc3cfc647b96414533e0dbee526b662f",
        "a2cb672926fd469d28be52bfbfe3c09c4ce1a3ad32a2738573726c4b44e4ce04",
    ),
    # nba
    "f6165a73480e8699756e5bd231a09b13a3b1cfd207ecdb90c674eacb9117a4ef": (
        "b3ebcac61caa77d9c48d66766a8042c8832da1f5ae1a627d62035d01c905cb12",
        "77645fa567210ba8ccf44bf38e2055eb6d0da3aeec6e517763cd73eb659e6f56",
        "d0ec336e3950ecf2ef5dba9c8ef2b9b7b28f9948f044aa080f9d77fd330a8885",
    ),
    # cbb
    "159ab04948d41102f5852208f9d0604ea049223d15f24d92587c1d3ea742a053": (
        "cf39646c9acb8fa2b17355d71e068b115ed92cb7b1ce976301ccaed614f161ab",
        "380e0ded0c9200e147a97023f620c92f6144dc915db366041e508b9bb3565191",
        "2a94d610fc76f144ecddc4275ba29a4db6ce988ab4f126830707e5f15d5a09a0",
    ),
    # wcbb
    "83ee321aa8c44397fd8b32c52cc4331bd7e5a089790f55670c74c5768dfbae1c": (
        "be6fe60970bba8b379fb2100980c6f474e03a6e9c07a301b70aff261e6b9d3e1",
        "96102e8cc05b11eab8922b16917f6836903f6a53b13cfa3a090d89945f6910cb",
        "4d8e4e67f2480d89f64921ce2335256c56b18e8e5930aeeb426c9ef652d4fd82",
    ),
    # wnba
    "1a3535e561b03cbbe868cb567b38f8bdfd5f2e40505359fc0e00abd04805d4ce": (
        "fe6f68c0c76e605045bcd4f11950363aa5ef16a2ddef47341f2965a511074c20",
        "1df56a58ccabd746ef77784f8cb3984a700b494b64231e6645321a7519073f81",
        "c0b91bb1b825ab43b290bf7604e24bbcb634ef245dcadec18429a2f09bcdd13f",
    ),
    # nhl
    "fb6ec8daefc14d1240db021e143d12b6f8768414d652d988eb804680abde6695": (
        "8431ec639301222a37996cb78a6202f1eb4d9e4a95c5f1afc68f37efdeb9eab7",
    ),
    # mlb
    "fdfdc5d270bc9ea3df662363ad1e84244ee7348ff137cd591cfb95135dd6d4b2": (
        "5dd08db64b4ec057d3290249d79b653f6cd297b9720669e5ace3f26808111173",
        "daff4c578d9c17031d675b3df7a5bc3eb23ed81d2d64225fce6991ccad0c3d66",
    ),
    # epl
    "a63c993605b744ead77dc771704f139e441afd8b950ff3d729d16ec01dfd824d": (
        "9fc9f05dff7b19bcdc6f75a0b83188618963a41f07094fc41043183757345353",
    ),
}
