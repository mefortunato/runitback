"""Play-by-play with Arrow-backed dtypes (missing values are pd.NA) must preprocess like NumPy-backed."""
import pandas as pd

from runitback.nfl.data import download
from runitback.nfl.data.preprocess import _candidates, _nan


def _pbp():
    return pd.DataFrame({
        "game_id": ["g"] * 3, "play_id": [1.0, 2.0, 3.0], "home_team": ["KC"] * 3, "away_team": ["BUF"] * 3,
        "posteam": ["KC", None, "KC"], "play_type": ["pass", None, "run"], "timeout": [0.0, 1.0, 0.0],
        "timeout_team": [None, "KC", None], "desc": ["a", "Timeout #1 by KC", "b"],
        "total_home_score": [0.0] * 3, "total_away_score": [0.0] * 3, "two_point_attempt": [0.0] * 3,
        "down": [1.0, None, 2.0], "qtr": [1.0] * 3, "quarter_seconds_remaining": [900.0, 800.0, 700.0],
        "ydstogo": [10.0] * 3, "yardline_100": [75.0] * 3,
    })


def test_nan_recognises_pandas_na():
    assert _nan(pd.NA) and _nan(None) and _nan(float("nan")) and not _nan("x")


def test_candidates_same_for_arrow_backed_columns():
    plain = _pbp()
    arrow = plain.convert_dtypes(dtype_backend="pyarrow")
    assert any(pd.api.types.is_extension_array_dtype(t) for t in arrow.dtypes)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "raw"} for r in rows]  # noqa: E731
    got, want = strip(_candidates(arrow)), strip(_candidates(plain))
    assert got == want and any(r["kind"] == "timeout" for r in got)


def test_load_raw_returns_numpy_backed(tmp_path):
    arrow = _pbp().convert_dtypes(dtype_backend="pyarrow")
    arrow = arrow.reindex(columns=download.COLUMNS)
    arrow.to_parquet(tmp_path / "pbp_2024.parquet")
    df = download.load_raw(2024, tmp_path)
    assert not any(pd.api.types.is_extension_array_dtype(t) for t in df.dtypes)
    assert df.play_type.isna().sum() == 1 and df.play_type[1] is not pd.NA
