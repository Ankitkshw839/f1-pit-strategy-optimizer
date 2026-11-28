"""Non-destructive lap anomaly and slow-lap classification (never blindly deletes slow laps)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def classify_lap_conditions(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit boolean flags explaining why each lap is normal, compromised, or invalid."""
    out = df.copy()
    out["is_missing_lap_time"] = out["lap_duration"].isna() | (out["lap_duration"] <= 0)
    out["is_lap_1"] = out["lap_number"] == 1
    out["is_pit_out_lap"] = out.get("is_pit_out_lap", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    out["is_pit_in_lap"] = out.get("is_pit_in_lap", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    out["is_sc_lap"] = out["track_status"].isin(["SC", "VSC"])
    out["is_red_flag_lap"] = out["track_status"] == "RED"
    out["is_yellow_lap"] = out["track_status"] == "YELLOW"
    out["is_rain_lap"] = (out["rainfall"].fillna(0) > 0) | out["compound"].isin(["INTERMEDIATE", "WET"])
    out["is_unknown_compound"] = out["compound"].isna() | (out["compound"] == "UNKNOWN")

    # Compute session-level green dry reference pace (using only green, non-pit, non-lap1 laps)
    ref_mask = (
        (~out["is_missing_lap_time"])
        & (~out["is_lap_1"])
        & (~out["is_pit_in_lap"])
        & (~out["is_pit_out_lap"])
        & (~out["is_sc_lap"])
        & (~out["is_red_flag_lap"])
        & (~out["is_rain_lap"])
    )
    session_medians = (
        out.loc[ref_mask]
        .groupby("session_key")["lap_duration"]
        .median()
        .rename("_session_ref_median")
    )
    out = out.merge(session_medians, on="session_key", how="left")
    ratio = out["lap_duration"] / out["_session_ref_median"]

    out["is_slow_outlier"] = (~out["is_missing_lap_time"]) & out["_session_ref_median"].notna() & (ratio > 1.15)
    out["is_extreme_slow_outlier"] = (~out["is_missing_lap_time"]) & out["_session_ref_median"].notna() & (ratio > 1.35)
    out["is_fast_corrupt_outlier"] = (~out["is_missing_lap_time"]) & out["_session_ref_median"].notna() & (ratio < 0.80)

    def _exclusion_reason(row: pd.Series) -> str:
        if row["is_missing_lap_time"]:
            return "missing_or_nonpositive_lap_time"
        if row["is_fast_corrupt_outlier"]:
            return "implausibly_fast_corrupt"
        if row["is_red_flag_lap"]:
            return "red_flag"
        if row["is_sc_lap"]:
            return "safety_car_or_vsc"
        if row["is_pit_in_lap"]:
            return "pit_in_lap"
        if row["is_pit_out_lap"]:
            return "pit_out_lap"
        if row["is_lap_1"]:
            return "standing_start_lap_1"
        if row["is_rain_lap"]:
            return "wet_or_rain_affected"
        if row["is_yellow_lap"]:
            return "yellow_flag"
        if row["is_extreme_slow_outlier"]:
            return "extreme_slow_traffic_damage_or_error"
        if row["is_slow_outlier"]:
            return "slow_traffic_or_offtrack"
        if row["is_unknown_compound"]:
            return "missing_compound"
        return "clean_green_dry_pace"

    out["pace_classification"] = out.apply(_exclusion_reason, axis=1)
    out["is_clean_green_dry"] = out["pace_classification"] == "clean_green_dry_pace"
    out = out.drop(columns=["_session_ref_median"])
    return out
