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
    # Main plus serving that encodes each distinct (team, season) once instead of once per matchup
    # (TransformerMatchupModel.predict_outputs): training is untouched and predictions are unchanged
    # (tests/wager/test_transformer.py; the NFL's are pinned bit for bit by
    # tests/wager/test_lineup_spec.py). Each maps to its code at origin/main (18b5653) and to the older
    # codes main already mapped that one to. The NHL has none of those: its moneylines for 2019-20 to
    # 2023-24 changed in 2a3a72e. Regenerate with scripts/equivalent_code.py after any later change to
    # hashed code.
    # nfl
    "2af3c5b6944e46c70130deef7f30cf3983e72d18dec603f90840937c7e237a43": (
        "69765203ac91b3cdaa1e263b57fd69c8b03830906eb13d7b444fb3b12b1404ea",
        "8555b661dcdec5e1831217e36ee1b6f62c38580bb8fae737b889de10d22f0e42",
        "3e8b80d26be776020101e7b33fc62a7a8570af855ce663773e6ec76c60aff2e6",
        "c22561d1d057952ff7adc2346a520979b3afd2a3b0c8018f291c2821a06cb016",
    ),
    # cfb
    "287f406e20aea9c8729bd48099cd37916c21fe316071bf44de9309e3bc9a4c4f": (
        "3e9b018058485ab0af9517d44122406530b6fdf7c6902bf3c8ae2ce74ed46148",
        "175f0113b5fd507a5ad7244652ce7646080ea84e63ce6f3888d7f4416ebb5267",
        "1c6e83efc64886c7d8bcc41fe0eea875fc3cfc647b96414533e0dbee526b662f",
        "a2cb672926fd469d28be52bfbfe3c09c4ce1a3ad32a2738573726c4b44e4ce04",
    ),
    # nba
    "c96b99929652215615e5716f2fa3144e67959864f2003c2f3bf3625240aae967": (
        "878efb889451a25833ddd7f2647b506541dfe7575885364192eb1269b12840ea",
        "b3ebcac61caa77d9c48d66766a8042c8832da1f5ae1a627d62035d01c905cb12",
        "77645fa567210ba8ccf44bf38e2055eb6d0da3aeec6e517763cd73eb659e6f56",
        "d0ec336e3950ecf2ef5dba9c8ef2b9b7b28f9948f044aa080f9d77fd330a8885",
    ),
    # cbb
    "e23c9276ad26f583cb9b05f35662137f974c86e1ce28cb062782ea49fbf50033": (
        "f367924a4a75a941695b5950eb288b81242dfcda51933002e1560bcf0f657c98",
        "cf39646c9acb8fa2b17355d71e068b115ed92cb7b1ce976301ccaed614f161ab",
        "380e0ded0c9200e147a97023f620c92f6144dc915db366041e508b9bb3565191",
        "2a94d610fc76f144ecddc4275ba29a4db6ce988ab4f126830707e5f15d5a09a0",
    ),
    # wcbb
    "abf55c0fc7c58a5e367cb59d41e12ecf15374ca7bca8bf2c5bb2e7de9f4aab53": (
        "b0722edd65d6fe6a8561813a667a50a98576ef39dddb3cc286fc18146305ec66",
        "be6fe60970bba8b379fb2100980c6f474e03a6e9c07a301b70aff261e6b9d3e1",
        "96102e8cc05b11eab8922b16917f6836903f6a53b13cfa3a090d89945f6910cb",
        "4d8e4e67f2480d89f64921ce2335256c56b18e8e5930aeeb426c9ef652d4fd82",
    ),
    # wnba
    "06d067b12249e1555661aa7d62faac7e00cff7fecff217f0d0cb0a54deaa59b1": (
        "12497005b1097c2df6b68c159d5204819ee13733073faf442afce1a3428c197c",
        "fe6f68c0c76e605045bcd4f11950363aa5ef16a2ddef47341f2965a511074c20",
        "1df56a58ccabd746ef77784f8cb3984a700b494b64231e6645321a7519073f81",
        "c0b91bb1b825ab43b290bf7604e24bbcb634ef245dcadec18429a2f09bcdd13f",
    ),
    # nhl
    "0f6f269b71682fa71813d91f78f3e8d4df9e519a97e689ebe99e0574ad28f472": (
        "4c4ef08e0824b862339422971aaef7fdb62af3e2eb729fbe2c062d6c2795bb9e",
    ),
    # mlb
    "f25b9b66e34576cd45e9617cc019c18dcaea82682910f718dc57bf1375f6512a": (
        "77ee32e13ac485c2e742962c17012694158082c8473c98db9370e1415e5eaa61",
        "5dd08db64b4ec057d3290249d79b653f6cd297b9720669e5ace3f26808111173",
        "daff4c578d9c17031d675b3df7a5bc3eb23ed81d2d64225fce6991ccad0c3d66",
    ),
    # epl
    "3772b42db7c6b68de52384d0c2008588bf2c676143d22fb8d10e4b3a01fd6974": (
        "6b65e3a993a5c60a2a0481d953dce6bb0f78fb529cb810480fd85a8de62c1467",
        "9fc9f05dff7b19bcdc6f75a0b83188618963a41f07094fc41043183757345353",
    ),
}
