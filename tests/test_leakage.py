"""Unit tests verifying that automated leakage audit catches intentional leakage violations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.evaluation.leakage_audit import (
    assert_unfitted_before_split,
    audit_causal_perturbation,
    audit_feature_columns,
    audit_split_boundaries,
    run_full_leakage_audit,
)
from src.features.feature_pipeline import LAP_TIME_FEATURE_COLS, build_feature_table


def _synthetic_laps(n_races: int = 4, laps_per_race: int = 12) -> pd.DataFrame:
    rows = []
    for r in range(n_races):
        sk = 1000 + r
        dt_str = f"2025-0{r + 1}-01T14:00:00Z"
        for lap in range(1, laps_per_race + 1):
            rows.append({
                "season": 2025,
                "session_key": sk,
                "date_start_session": dt_str,
                "circuit_short_name": "Lusail",
                "driver_number": 1,
                "driver_code": "VER",
                "team_name": "Red Bull Racing",
                "lap_number": lap,
                "lap_duration": 86.0 + 0.05 * lap,
                "is_clean_green_dry": lap > 1,
                "compound": "MEDIUM",
                "tyre_age": float(lap - 1),
                "lap_in_stint": float(lap),
                "stint_number": 1.0,
                "tyre_age_at_start": 0.0,
                "track_temperature": 30.0,
                "air_temperature": 24.0,
                "humidity": 60.0,
                "wind_speed": 2.0,
                "rainfall": 0.0,
                "track_status": "GREEN",
                "position_at_lap_start": 1.0,
                "grid_position": 1.0,
                "quali_position": 1.0,
            })
    return pd.DataFrame(rows)


def test_clean_pipeline_passes_leakage_audit():
    raw = _synthetic_laps()
    feat_df = build_feature_table(raw)
    tr = feat_df[feat_df["session_key"].isin({1000, 1001})]
    va = feat_df[feat_df["session_key"] == 1002]
    te = feat_df[feat_df["session_key"] == 1003]
    res = run_full_leakage_audit(
        feature_cols=LAP_TIME_FEATURE_COLS,
        train_df=tr,
        val_df=va,
        test_df=te,
        raw_sample_df=raw,
        feature_builder=build_feature_table,
        unfitted_pipeline=StandardScaler(),
    )
    assert res.passed is True, f"Unexpected violations: {res.violations}"


def test_audit_catches_forbidden_post_race_and_target_columns():
    bad_cols = LAP_TIME_FEATURE_COLS + ["final_position", "lap_duration", "unknown_future_feat"]
    v = audit_feature_columns(bad_cols)
    assert len(v) == 3


def test_audit_catches_session_overlap_and_chronological_violation():
    raw = _synthetic_laps()
    tr = raw[raw["session_key"].isin({1000, 1002})]  # 1002 overlaps AND is later than 1001!
    va = raw[raw["session_key"] == 1002]
    te = raw[raw["session_key"] == 1001]
    v = audit_split_boundaries(tr, va, te, enforce_chronological=True)
    assert any("overlap" in msg.lower() for msg in v)
    assert any("chronological" in msg.lower() for msg in v)


def test_audit_catches_future_lookahead_feature():
    raw = _synthetic_laps(n_races=1, laps_per_race=10)

    def leaky_builder(df: pd.DataFrame) -> pd.DataFrame:
        out = build_feature_table(df)
        # Intentionally inject future lap duration shift(-1) into a causal feature column!
        out["prev_lap_duration"] = out.groupby(["session_key", "driver_number"])["lap_duration"].shift(-1)
        return out

    v = audit_causal_perturbation(raw, leaky_builder, LAP_TIME_FEATURE_COLS)
    assert len(v) > 0


def test_audit_catches_prefitted_scaler():
    scaler = StandardScaler().fit(np.array([[1.0], [2.0]]))
    v = assert_unfitted_before_split(scaler)
    assert len(v) == 1
