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
    # #121 (ESPN line orientation for the NHL and MLB): espn.py's join_lines flips only where the odds' home
    # team is known and differs from the game's (the same games as before for ESPN-keyed tables: a line
    # with no game was dropped by the merge either way), and events_frame / match_events / event_lines
    # are used by the NHL and MLB alone. So the other sports' games tables, and so their backtests, are
    # unchanged. Each maps to its code at b05ad80, the last Train predictions run (2026-12-02).
    # nfl
    "3e8b80d26be776020101e7b33fc62a7a8570af855ce663773e6ec76c60aff2e6": (
        "c22561d1d057952ff7adc2346a520979b3afd2a3b0c8018f291c2821a06cb016",
    ),
    # cfb
    "1c6e83efc64886c7d8bcc41fe0eea875fc3cfc647b96414533e0dbee526b662f": (
        "a2cb672926fd469d28be52bfbfe3c09c4ce1a3ad32a2738573726c4b44e4ce04",
    ),
    # nba
    "77645fa567210ba8ccf44bf38e2055eb6d0da3aeec6e517763cd73eb659e6f56": (
        "d0ec336e3950ecf2ef5dba9c8ef2b9b7b28f9948f044aa080f9d77fd330a8885",
    ),
    # cbb
    "380e0ded0c9200e147a97023f620c92f6144dc915db366041e508b9bb3565191": (
        "2a94d610fc76f144ecddc4275ba29a4db6ce988ab4f126830707e5f15d5a09a0",
    ),
    # wcbb
    "96102e8cc05b11eab8922b16917f6836903f6a53b13cfa3a090d89945f6910cb": (
        "4d8e4e67f2480d89f64921ce2335256c56b18e8e5930aeeb426c9ef652d4fd82",
    ),
    # wnba
    "1df56a58ccabd746ef77784f8cb3984a700b494b64231e6645321a7519073f81": (
        "c0b91bb1b825ab43b290bf7604e24bbcb634ef245dcadec18429a2f09bcdd13f",
    ),
    # W2: the WNBA's player-value lineup layout on its Sport (read only by a model with lineup
    # features, and by the lineup editor) and the RUNITBACK_WNBA_PLAYER_VALUES switch: without it the
    # WNBA model trains and predicts as before. The WNBA code before W2.
    # wnba
    "38cc78ef0acc5541a8d428c6f9dfc1b89acc413f8aff443c8c504046bc05c8de": (
        "08fc830245c03bdd9d5af9c7e9ebbb2724516675ef5179503db2d9893d53a16d",
    ),
    # Weekly power rankings for college basketball (``ranking_every``),
    # and the main model backtesting the season it validated on (under keys
    # of its own): every other sport's seasons from a backtest model are
    # produced as before.
    # nfl
    "086f4177a50b208cd7ed856a2e578f66ce09c37ada43721ba024303b9cb6f458": (
        "9f8bdd5b6fe3111ee009e08c0e54bedd127ad0c59cb42c0e9d8465eb08db684d",
    ),
    # cfb
    "e3b4384602cf56a0d1937ce838fd379a2fc24d7ab8d8e539dee9d293cf5b4748": (
        "3fcdd4044659df88f9f195100a1708ef40794e8b8b059056df1de39151b5cea9",
    ),
    # nba
    "b951c2e2523bfd7644d897bc8de62ce7cfb30e63dcb640849c5e3c848c070dab": (
        "e0e6dc1367a80f3c528254c80fcd0a741f377f4966e0cdc4abc9b7e49c100ac6",
    ),
    # wnba
    "2efa07541d3349901651aa6098e009ecc5b5324c3bc830048ca373aea124f29f": (
        "5f3572bf56b9d982c22886186910b1f2bb5e9a70ed57aeef20499266ec33af2b",
    ),
    # nhl
    "910500b668ce68f236413adfb184cdb5e8fb4d7c92e8648a239a11f03e0083f5": (
        "f1b5541a229ceaf439d50e8b4336daa2ce3d42312979c7ac431b115126a9fc6e",
    ),
    # mlb
    "c6b81294866cf1e201f8fb96cee17ab6691da011000a10ad0d5200f00f2904a3": (
        "8158c871cd70aabecfa85bd55019e1c18a2e199ae98a4557db53f62e95c2342c",
    ),
    # S4c (mlb), S4d (cfb) and S4a (nba, wnba, cbb, wcbb): sports ported from sportsml and added
    # to BUILTIN_SPORTS (core/sport.py); nothing the NFL trains on or predicts with changed. The
    # NFL code after S4d, after S4c, and before either.
    # nfl
    "5a7e94f366292c2a6bf12774a323fb5098f78465e6b47b1c3a9ee44ddf7aa4d4": (
        "174f47a238ad1c9bdf44a97bffe1ce5d61065a2ed14e1bfa0532855708513074",
        "f297abba0effffa148a4e535957011d0747e2d1b34e55127f705e8045dd3e028",
        "d51c92ffb1132c3abdc0a5ece6a07f8f881b88a35ae694c7b4ff5b1e73246922",
    ),
}
