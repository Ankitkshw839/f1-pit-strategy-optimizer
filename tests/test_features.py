"""Unit tests for causal feature generation."""
from __future__ import annotations

import pandas as pd
from src.features.feature_pipeline import build_feature_table


def test_causal_lags_and_fuel_proxy():
    df = pd.DataFrame([
        {
            "season": 2025, "session_key": 1, "date_start_session": "2025-05-01T14:00:00Z",
            "circuit_short_name": "Lusail", "driver_number": 4, "driver_code": "NOR",
            "team_name": "McLaren", "lap_number": lap, "lap_duration": 85.0 + 0.1 * lap,
            "is_clean_green_dry": True, "compound": "SOFT", "tyre_age": float(lap - 1),
            "lap_in_stint": float(lap), "stint_number": 1.0, "tyre_age_at_start": 0.0,
            "track_temperature": 31.0, "air_temperature": 25.0, "humidity": 55.0,
            "wind_speed": 3.0, "rainfall": 0.0, "track_status": "GREEN",
            "position_at_lap_start": 2.0, "grid_position": 2.0, "quali_position": 2.0,
        }
        for lap in range(1, 7)
    ])
    feats = build_feature_table(df)
    assert pd.isna(feats.loc[0, "prev_lap_duration"])
    assert feats.loc[1, "prev_lap_duration"] == 85.1
    assert feats.loc[0, "fuel_remaining_proxy"] > feats.loc[5, "fuel_remaining_proxy"]
    assert (feats["track_air_temp_diff"] == 6.0).all()
