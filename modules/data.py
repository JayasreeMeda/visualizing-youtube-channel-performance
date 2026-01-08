# modules/data.py
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^\w]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def _to_number(s: pd.Series) -> pd.Series:
    """Convert messy numeric strings to numeric; keeps numeric dtypes unchanged."""
    if s.dtype.kind in "biufc":
        return s
    cleaned = s.astype(str).str.replace(r"[^0-9\.\-eE]+", "", regex=True)
    return pd.to_numeric(cleaned.replace({"": np.nan, "nan": np.nan}), errors="coerce")


def _coerce_likely_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    keys = [
        "sub", "view", "upload", "earn", "population",
        "unemployment", "education", "latitude", "longitude",
        "rank", "created",
    ]
    likely_numeric = [c for c in df.columns if any(k in c for k in keys)]
    for c in likely_numeric:
        df[c] = _to_number(df[c])
    return df


def _add_features(df: pd.DataFrame, current_year: int = 2025) -> pd.DataFrame:
    df = df.copy()

    if "uploads" in df.columns and "video_views" in df.columns:
        df["views_per_upload"] = np.where(
            df["uploads"] > 0, df["video_views"] / df["uploads"], np.nan
        )
    else:
        df["views_per_upload"] = np.nan

    if "subscribers" in df.columns and "video_views" in df.columns:
        df["views_per_subscriber"] = np.where(
            df["subscribers"] > 0, df["video_views"] / df["subscribers"], np.nan
        )
    else:
        df["views_per_subscriber"] = np.nan

    if "created_year" in df.columns:
        df["years_active"] = (current_year - df["created_year"]).clip(lower=0)

    return df


def load_youtube_df(csv_path: str | Path, current_year: int = 2025) -> pd.DataFrame:
    """
    Load + clean YouTube dataset (GlobalYouTubeStatistics.csv style) and add derived features.
    Returns a ready-to-plot DataFrame.
    """
    csv_path = Path(csv_path)
    df_raw = pd.read_csv(csv_path, encoding="latin1")
    df = _normalize_columns(df_raw)
    df = _coerce_likely_numeric(df)
    df = df.drop_duplicates()
    df = _add_features(df, current_year=current_year)
    return df


def pick_group_col(df: pd.DataFrame) -> str:
    """Best available categorical grouping column."""
    if "category" in df.columns:
        return "category"
    if "channel_type" in df.columns:
        return "channel_type"
    return "country"


def missingness_table(df: pd.DataFrame, top_k: int = 15) -> pd.Series:
    """Return top-k columns by missingness rate."""
    return df.isna().mean().sort_values(ascending=False).head(top_k)
