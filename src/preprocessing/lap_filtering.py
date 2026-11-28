"""Task-specific lap filters for tyre degradation, lap-time forecasting, and pit loss."""
from __future__ import annotations

import pandas as pd


def filter_for_degradation(df: pd.DataFrame) -> pd.DataFrame:
    """Select clean green-flag dry race laps with valid compound and tyre age."""
    mask = (
        (df["session_name"] == "Race")
        & df["is_clean_green_dry"]
        & df["compound"].isin(["SOFT", "MEDIUM", "HARD"])
        & df["tyre_age"].notna()
        & (df["tyre_age"] >= 0)
        & df["lap_duration"].notna()
    )
    return df.loc[mask].copy()


def filter_for_lap_time_model(df: pd.DataFrame) -> pd.DataFrame:
    """Select valid race laps (green, yellow, or wet — excluding corrupt/missing/red-flag)."""
    mask = (
        (df["session_name"] == "Race")
        & (~df["is_missing_lap_time"])
        & (~df["is_fast_corrupt_outlier"])
        & (~df["is_red_flag_lap"])
        & (~df["is_extreme_slow_outlier"])
        & df["compound"].isin(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"])
    )
    return df.loc[mask].copy()
