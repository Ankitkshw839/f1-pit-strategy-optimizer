"""Validation checks for raw downloaded datasets before preprocessing."""
from __future__ import annotations

from typing import Any
import pandas as pd


def validate_sessions_df(df: pd.DataFrame) -> dict[str, Any]:
    required = {"session_key", "meeting_key", "year", "session_name", "circuit_short_name"}
    missing_cols = sorted(required - set(df.columns))
    dups = int(df.duplicated(subset=["session_key"]).sum()) if "session_key" in df.columns else 0
    return {
        "rows": int(len(df)),
        "missing_required_columns": missing_cols,
        "duplicate_session_keys": dups,
        "is_valid": len(missing_cols) == 0 and len(df) > 0,
    }


def validate_laps_df(df: pd.DataFrame) -> dict[str, Any]:
    required = {"session_key", "driver_number", "lap_number", "lap_duration"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols or df.empty:
        return {
            "rows": int(len(df)),
            "missing_required_columns": missing_cols,
            "duplicate_driver_laps": 0,
            "is_valid": False,
        }
    dups = int(df.duplicated(subset=["session_key", "driver_number", "lap_number"]).sum())
    return {
        "rows": int(len(df)),
        "missing_required_columns": missing_cols,
        "duplicate_driver_laps": dups,
        "null_lap_duration": int(df["lap_duration"].isna().sum()),
        "is_valid": True,
    }
