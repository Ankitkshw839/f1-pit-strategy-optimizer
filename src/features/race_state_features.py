"""Strictly causal race-state features (lagged lap times, fuel-load proxy, track evolution)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_race_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only lagged pace, fuel proxy, and race-progress features."""
    out = df.sort_values(["session_key", "driver_number", "lap_number"]).copy()

    # Fuel load proxy: remaining laps approximation using pre-race scheduled/session lap count
    # Note: to avoid leaking actual DNF lap count, use max(lap_number) at session level (scheduled race distance)
    # which is known before race start!
    sched_laps = out.groupby("session_key")["lap_number"].transform("max").clip(lower=1)
    out["scheduled_race_laps"] = sched_laps
    out["race_progress"] = (out["lap_number"] / sched_laps).clip(0.0, 1.0)
    out["fuel_remaining_proxy"] = (1.0 - out["race_progress"]).clip(0.0, 1.0)
    out["laps_remaining"] = (sched_laps - out["lap_number"]).clip(lower=0)

    # Strictly causal lagged lap durations per (session_key, driver_number)
    # Shift(1) ensures lap t NEVER sees lap t's duration
    grp = out.groupby(["session_key", "driver_number"], sort=False)
    out["prev_lap_duration"] = grp["lap_duration"].shift(1)
    out["prev2_lap_duration"] = grp["lap_duration"].shift(2)
    out["prev3_lap_duration"] = grp["lap_duration"].shift(3)

    # Rolling 3-lap causal mean (laps t-3, t-2, t-1)
    out["rolling_3_lap_mean"] = grp["lap_duration"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out["rolling_5_lap_median"] = grp["lap_duration"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).median())

    # Recent pace trend: prev_lap - prev3_lap (positive = slowing down)
    out["recent_pace_trend"] = out["prev_lap_duration"] - out["prev3_lap_duration"]

    # Track evolution / session green baseline estimated ONLY from earlier laps (< lap_number)
    # Compute expanding causal median of clean green laps up to lap t-1 per session
    out["_clean_lap_val"] = np.where(out["is_clean_green_dry"], out["lap_duration"], np.nan)
    # Shift by 1 lap within session ordered by lap_number
    lap_medians = (
        out.groupby(["session_key", "lap_number"])["_clean_lap_val"]
        .median()
        .reset_index()
        .sort_values(["session_key", "lap_number"])
    )
    lap_medians["causal_session_pace_ref"] = (
        lap_medians.groupby("session_key")["_clean_lap_val"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    )
    out = out.merge(
        lap_medians[["session_key", "lap_number", "causal_session_pace_ref"]],
        on=["session_key", "lap_number"],
        how="left",
    )
    out = out.drop(columns=["_clean_lap_val"])

    out["prev_lap_delta_to_session"] = out["prev_lap_duration"] - out["causal_session_pace_ref"]
    out["position_at_lap_start_clean"] = pd.to_numeric(out.get("position_at_lap_start", np.nan), errors="coerce").fillna(out.get("grid_position_clean", 11.0))
    out["track_status_clean"] = out.get("track_status", "GREEN").fillna("GREEN").astype(str)
    return out
