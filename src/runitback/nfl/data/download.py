"""Download NFL play-by-play from the nflverse releases, cached as parquet."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
NFLVERSE_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"

RETRIES = 5

COLUMNS = [
    "game_id", "play_id", "season", "season_type", "week", "home_team", "away_team", "posteam", "defteam",
    "qtr", "quarter_seconds_remaining", "down", "ydstogo", "yardline_100", "play_type",
    "yards_gained", "complete_pass", "interception", "sack", "fumble_lost", "field_goal_result",
    "extra_point_result", "two_point_conv_result", "two_point_attempt", "timeout", "timeout_team",
    "total_home_score", "total_away_score", "desc", "home_score", "away_score", "epa", "game_date",
]


def download_season(season: int, raw_dir: Path, force: bool = False) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"pbp_{season}.parquet"
    if path.exists() and not force:
        return path
    # read the nflverse release directly: sportsdataverse's wrapper can return Arrow-backed dtypes
    # GitHub release downloads occasionally reset the connection: retry with backoff
    url = NFLVERSE_URL.format(season=season)
    for attempt in range(1, RETRIES + 1):
        try:
            df = pd.read_parquet(url)
            break
        except OSError as e:  # URLError / ConnectionResetError / HTTPError are OSErrors
            if attempt == RETRIES:
                raise
            wait = 5 * 2 ** (attempt - 1)
            log.warning("%s: %s; retrying in %ss (%d/%d)", url, e, wait, attempt, RETRIES)
            time.sleep(wait)
    df.to_parquet(path)
    return path


def load_raw(season: int, raw_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(raw_dir / f"pbp_{season}.parquet", columns=COLUMNS)
    # cached files written with Arrow-backed / nullable dtypes: back to NumPy-backed, missing values as NaN
    for c in df.columns:
        if pd.api.types.is_extension_array_dtype(df[c].dtype):
            col = df[c]
            df[c] = col.astype("float64") if col.dtype.kind in "biuf" else col.astype(object).where(col.notna(), np.nan)
    return df
