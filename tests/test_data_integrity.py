"""Unit tests for data validation, duplicate handling, stint age, and non-destructive lap flagging."""
from __future__ import annotations

import pandas as pd
from src.data.data_validator import validate_laps_df, validate_sessions_df
from src.preprocessing.outlier_detection import classify_lap_conditions
from src.preprocessing.tyre_stints import attach_stints_to_laps


def test_validate_sessions_and_laps():
    sessions = pd.DataFrame([
        {"session_key": 100, "meeting_key": 10, "year": 2025, "session_name": "Race", "circuit_short_name": "Lusail"}
    ])
    assert validate_sessions_df(sessions)["is_valid"] is True

    laps = pd.DataFrame([
        {"session_key": 100, "driver_number": 1, "lap_number": 1, "lap_duration": 95.0},
        {"session_key": 100, "driver_number": 1, "lap_number": 1, "lap_duration": 95.0},
    ])
    res = validate_laps_df(laps)
    assert res["is_valid"] is True
    assert res["duplicate_driver_laps"] == 1


def test_stint_prior_mileage_and_slow_lap_classification():
    laps = pd.DataFrame([
        {"session_key": 1, "driver_number": 1, "lap_number": 1, "lap_duration": 98.0, "is_pit_out_lap": False, "is_pit_in_lap": False, "track_status": "GREEN", "rainfall": 0.0},
        {"session_key": 1, "driver_number": 1, "lap_number": 2, "lap_duration": 85.0, "is_pit_out_lap": False, "is_pit_in_lap": False, "track_status": "GREEN", "rainfall": 0.0},
        {"session_key": 1, "driver_number": 1, "lap_number": 3, "lap_duration": 85.2, "is_pit_out_lap": False, "is_pit_in_lap": False, "track_status": "GREEN", "rainfall": 0.0},
        {"session_key": 1, "driver_number": 1, "lap_number": 4, "lap_duration": 122.0, "is_pit_out_lap": False, "is_pit_in_lap": False, "track_status": "SC", "rainfall": 0.0},
    ])
    stints = pd.DataFrame([
        {"session_key": 1, "driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 4, "compound": "MEDIUM", "tyre_age_at_start": 8}
    ])
    joined = attach_stints_to_laps(laps, stints)
    # Lap 1 has prior 8 laps -> tyre_age=8, lap 2 -> 9, lap 3 -> 10
    assert list(joined["tyre_age"]) == [8.0, 9.0, 10.0, 11.0]

    classified = classify_lap_conditions(joined)
    # All 4 rows retained (non-destructive), lap 4 flagged as safety_car_or_vsc, laps 2-3 clean
    assert len(classified) == 4
    assert classified.loc[3, "pace_classification"] == "safety_car_or_vsc"
    assert list(classified["is_clean_green_dry"]) == [False, True, True, False]
