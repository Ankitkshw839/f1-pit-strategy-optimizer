"""Unified feature engineering pipeline and explicit Feature Availability Policy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd

from src.features.circuit_features import add_circuit_features
from src.features.driver_features import add_driver_features
from src.features.race_state_features import add_race_state_features
from src.features.tyre_features import add_tyre_features
from src.features.weather_features import add_weather_features


@dataclass(frozen=True)
class FeaturePolicyEntry:
    name: str
    source: str
    availability: str  # pre_race | in_race_causal
    description: str


FEATURE_POLICY: Dict[str, FeaturePolicyEntry] = {
    "circuit_key_name": FeaturePolicyEntry("circuit_key_name", "OpenF1 sessions", "pre_race", "Circuit identifier"),
    "is_2026_gen": FeaturePolicyEntry("is_2026_gen", "OpenF1 sessions", "pre_race", "2026 technical regulation indicator"),
    "driver_code_clean": FeaturePolicyEntry("driver_code_clean", "OpenF1 drivers", "pre_race", "Driver 3-letter code"),
    "team_name_clean": FeaturePolicyEntry("team_name_clean", "OpenF1 drivers", "pre_race", "Constructor name"),
    "grid_position_clean": FeaturePolicyEntry("grid_position_clean", "Jolpica results (grid)", "pre_race", "Starting grid position"),
    "quali_position_clean": FeaturePolicyEntry("quali_position_clean", "Jolpica qualifying", "pre_race", "Qualifying rank"),
    "scheduled_race_laps": FeaturePolicyEntry("scheduled_race_laps", "FIA event distance", "pre_race", "Scheduled race lap distance"),
    "compound": FeaturePolicyEntry("compound", "OpenF1 stints", "in_race_causal", "Current stint tyre compound"),
    "compound_softness": FeaturePolicyEntry("compound_softness", "Derived from compound", "in_race_causal", "Ordinal softness index"),
    "tyre_age_clean": FeaturePolicyEntry("tyre_age_clean", "OpenF1 stints", "in_race_causal", "Cumulative laps on current tyre set"),
    "tyre_age_sq": FeaturePolicyEntry("tyre_age_sq", "Derived from tyre_age", "in_race_causal", "Quadratic tyre age term"),
    "tyre_age_log1p": FeaturePolicyEntry("tyre_age_log1p", "Derived from tyre_age", "in_race_causal", "Log tyre age term"),
    "lap_in_stint_clean": FeaturePolicyEntry("lap_in_stint_clean", "OpenF1 stints", "in_race_causal", "Current stint lap counter"),
    "stint_number_clean": FeaturePolicyEntry("stint_number_clean", "OpenF1 stints", "in_race_causal", "Current stint index"),
    "is_used_tyre_at_stint_start": FeaturePolicyEntry("is_used_tyre_at_stint_start", "OpenF1 stints", "in_race_causal", "Whether set had prior mileage"),
    "lap_number": FeaturePolicyEntry("lap_number", "OpenF1 laps", "in_race_causal", "Current lap number"),
    "race_progress": FeaturePolicyEntry("race_progress", "Derived from lap_number / scheduled_race_laps", "in_race_causal", "Fraction of race completed"),
    "fuel_remaining_proxy": FeaturePolicyEntry("fuel_remaining_proxy", "Derived 1 - race_progress", "in_race_causal", "Remaining fuel load proxy"),
    "laps_remaining": FeaturePolicyEntry("laps_remaining", "Derived scheduled_race_laps - lap_number", "in_race_causal", "Laps remaining in race"),
    "track_temp_clean": FeaturePolicyEntry("track_temp_clean", "OpenF1 weather (backward asof)", "in_race_causal", "Track temperature at lap start"),
    "air_temp_clean": FeaturePolicyEntry("air_temp_clean", "OpenF1 weather (backward asof)", "in_race_causal", "Air temperature at lap start"),
    "humidity_clean": FeaturePolicyEntry("humidity_clean", "OpenF1 weather (backward asof)", "in_race_causal", "Relative humidity at lap start"),
    "wind_speed_clean": FeaturePolicyEntry("wind_speed_clean", "OpenF1 weather (backward asof)", "in_race_causal", "Wind speed at lap start"),
    "rainfall_clean": FeaturePolicyEntry("rainfall_clean", "OpenF1 weather (backward asof)", "in_race_causal", "Rain flag at lap start"),
    "track_air_temp_diff": FeaturePolicyEntry("track_air_temp_diff", "Derived weather", "in_race_causal", "Track minus air temperature"),
    "track_status_clean": FeaturePolicyEntry("track_status_clean", "OpenF1 race_control (backward asof)", "in_race_causal", "Track status at lap start"),
    "position_at_lap_start_clean": FeaturePolicyEntry("position_at_lap_start_clean", "OpenF1 position (backward asof)", "in_race_causal", "Track position at lap start"),
    "prev_lap_duration": FeaturePolicyEntry("prev_lap_duration", "OpenF1 laps (shift 1)", "in_race_causal", "Previous lap duration"),
    "prev2_lap_duration": FeaturePolicyEntry("prev2_lap_duration", "OpenF1 laps (shift 2)", "in_race_causal", "Lap t-2 duration"),
    "prev3_lap_duration": FeaturePolicyEntry("prev3_lap_duration", "OpenF1 laps (shift 3)", "in_race_causal", "Lap t-3 duration"),
    "rolling_3_lap_mean": FeaturePolicyEntry("rolling_3_lap_mean", "OpenF1 laps (causal rolling 3)", "in_race_causal", "Mean of previous 3 laps"),
    "rolling_5_lap_median": FeaturePolicyEntry("rolling_5_lap_median", "OpenF1 laps (causal rolling 5)", "in_race_causal", "Median of previous 5 laps"),
    "recent_pace_trend": FeaturePolicyEntry("recent_pace_trend", "OpenF1 laps (shift 1 - shift 3)", "in_race_causal", "Recent 2-lap pace delta"),
    "causal_session_pace_ref": FeaturePolicyEntry("causal_session_pace_ref", "OpenF1 laps (expanding < t)", "in_race_causal", "Expanding green-lap session median up to t-1"),
    "prev_lap_delta_to_session": FeaturePolicyEntry("prev_lap_delta_to_session", "Derived causal", "in_race_causal", "Previous lap delta vs causal session ref"),
}

FORBIDDEN_LEAKAGE_COLUMNS = {
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
    "i1_speed",
    "i2_speed",
    "st_speed",
    "lap_end",
    "final_position",
    "points",
    "dnf",
    "dns",
    "dsq",
    "pit_duration",
    "stop_duration",
    "lane_duration",
    "is_pit_in_lap",
    "degradation_target",
}


DEGRADATION_FEATURE_COLS: List[str] = [
    "circuit_key_name",
    "is_2026_gen",
    "driver_code_clean",
    "team_name_clean",
    "compound",
    "compound_softness",
    "tyre_age_clean",
    "tyre_age_sq",
    "tyre_age_log1p",
    "lap_in_stint_clean",
    "stint_number_clean",
    "is_used_tyre_at_stint_start",
    "lap_number",
    "race_progress",
    "fuel_remaining_proxy",
    "track_temp_clean",
    "air_temp_clean",
    "humidity_clean",
    "track_air_temp_diff",
]

LAP_TIME_FEATURE_COLS: List[str] = DEGRADATION_FEATURE_COLS + [
    "grid_position_clean",
    "quali_position_clean",
    "laps_remaining",
    "wind_speed_clean",
    "rainfall_clean",
    "track_status_clean",
    "position_at_lap_start_clean",
    "prev_lap_duration",
    "prev2_lap_duration",
    "prev3_lap_duration",
    "rolling_3_lap_mean",
    "rolling_5_lap_median",
    "recent_pace_trend",
    "causal_session_pace_ref",
    "prev_lap_delta_to_session",
]


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Run all strictly causal feature transformers and compute degradation target."""
    out = add_circuit_features(df)
    out = add_driver_features(out)
    out = add_tyre_features(out)
    out = add_weather_features(out)
    out = add_race_state_features(out)

    # Compute inferred tyre degradation target for clean green dry laps:
    # Degradation effect = (lap_duration - causal_baseline_fresh_pace) adjusted for fuel burn!
    # Wait: to avoid target leakage into features, we NEVER put any target-derived value into features!
    # Specifically: for each (session_key, driver_number, stint_number), let stint_fresh_ref be the
    # fastest clean green lap in the first 3 green laps of that stint (or driver's early-stint pace),
    # and adjust for fuel burn (0.055 s/lap * (lap_number - ref_lap_number)) so fuel lightness does NOT
    # mask tyre degradation!
    out["fuel_adjusted_lap_time"] = out["lap_duration"] + 0.055 * (out["lap_number"] - 1)
    clean_mask = out["is_clean_green_dry"] & out["lap_duration"].notna()

    # Stint-level early baseline (only computed on training/evaluation targets, never as a feature!)
    early_stint = (
        out.loc[clean_mask & (out["lap_in_stint_clean"] <= 4)]
        .groupby(["session_key", "driver_number", "stint_number"])["fuel_adjusted_lap_time"]
        .median()
        .rename("_stint_early_fuel_adj_pace")
    )
    out = out.merge(early_stint, on=["session_key", "driver_number", "stint_number"], how="left")
    out["degradation_delta_sec"] = np.where(
        clean_mask & out["_stint_early_fuel_adj_pace"].notna(),
        out["fuel_adjusted_lap_time"] - out["_stint_early_fuel_adj_pace"],
        np.nan,
    )
    out = out.drop(columns=["_stint_early_fuel_adj_pace"])
    return out
