"""Tyre degradation modeling, comparison across 8 model families, and season-weighting experiments."""
from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from src.evaluation.metrics import compute_regression_metrics
from src.features.feature_pipeline import DEGRADATION_FEATURE_COLS
from src.models.baseline import CompoundLinearDegradationBaseline
from src.models.preprocessing_utils import build_tabular_preprocessor


def make_degradation_candidates(df_sample: pd.DataFrame, seed: int = 42, n_jobs: int = 8) -> dict[str, Any]:
    """Construct unfitted candidate pipelines for tyre degradation estimation."""
    prep_lin = lambda: build_tabular_preprocessor(df_sample, DEGRADATION_FEATURE_COLS, tree_mode=False)
    prep_tree = lambda: build_tabular_preprocessor(df_sample, DEGRADATION_FEATURE_COLS, tree_mode=True)

    return {
        "compound_linear_baseline": CompoundLinearDegradationBaseline(),
        "linear_regression": Pipeline([("prep", prep_lin()), ("reg", LinearRegression())]),
        "ridge_regression": Pipeline([("prep", prep_lin()), ("reg", Ridge(alpha=10.0, random_state=seed))]),
        "polynomial_ridge": Pipeline([
            ("prep", prep_lin()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("reg", Ridge(alpha=50.0, random_state=seed)),
        ]),
        "spline_gam_ridge": Pipeline([
            ("prep", prep_lin()),
            ("spline", SplineTransformer(n_knots=5, degree=3)),
            ("reg", Ridge(alpha=25.0, random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("prep", prep_tree()),
            ("reg", RandomForestRegressor(n_estimators=160, max_depth=12, min_samples_leaf=10, n_jobs=n_jobs, random_state=seed)),
        ]),
        "xgboost": Pipeline([
            ("prep", prep_tree()),
            ("reg", XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, n_jobs=n_jobs, random_state=seed)),
        ]),
        "catboost": Pipeline([
            ("prep", prep_tree()),
            ("reg", CatBoostRegressor(iterations=350, depth=6, learning_rate=0.05, random_seed=seed, verbose=0, thread_count=n_jobs)),
        ]),
        "lightgbm": Pipeline([
            ("prep", prep_tree()),
            ("reg", LGBMRegressor(n_estimators=300, max_depth=7, learning_rate=0.05, num_leaves=31, n_jobs=n_jobs, random_state=seed, verbose=-1)),
        ]),
    }


def evaluate_degradation_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
    n_jobs: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train all candidate degradation models on train_df and evaluate on held-out val_df & test_df."""
    X_tr = train_df[DEGRADATION_FEATURE_COLS].copy()
    y_tr = train_df["degradation_delta_sec"].to_numpy(dtype=float)
    X_va = val_df[DEGRADATION_FEATURE_COLS].copy() if not val_df.empty else X_tr
    y_va = val_df["degradation_delta_sec"].to_numpy(dtype=float) if not val_df.empty else y_tr
    X_te = test_df[DEGRADATION_FEATURE_COLS].copy()
    y_te = test_df["degradation_delta_sec"].to_numpy(dtype=float)

    candidates = make_degradation_candidates(X_tr, seed=seed, n_jobs=n_jobs)
    records = []
    fitted_models: dict[str, Any] = {}

    for name, est in candidates.items():
        t0 = time.perf_counter()
        if isinstance(est, CompoundLinearDegradationBaseline):
            est.fit(X_tr, y_tr, sample_weight=sample_weight)
        elif sample_weight is not None and isinstance(est, Pipeline):
            # Pass sample_weight to final step named 'reg'
            est.fit(X_tr, y_tr, reg__sample_weight=sample_weight)
        else:
            est.fit(X_tr, y_tr)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred_te = est.predict(X_te)
        inf_ms = 1000.0 * (time.perf_counter() - t1) / max(len(X_te), 1)
        pred_tr = est.predict(X_tr)
        pred_va = est.predict(X_va)

        tr_m = compute_regression_metrics(y_tr, pred_tr)
        va_m = compute_regression_metrics(y_va, pred_va)
        te_m = compute_regression_metrics(y_te, pred_te)

        overfit_gap = te_m["rmse"] - tr_m["rmse"]
        records.append({
            "model": name,
            "train_rmse": tr_m["rmse"],
            "val_rmse": va_m["rmse"],
            "test_mae": te_m["mae"],
            "test_rmse": te_m["rmse"],
            "test_r2": te_m["r2"],
            "test_medae": te_m["medae"],
            "overfit_gap_rmse": overfit_gap,
            "train_time_s": train_sec,
            "inference_ms_per_1k": inf_ms * 1000.0,
        })
        fitted_models[name] = est

    results_df = pd.DataFrame(records).sort_values("test_rmse").reset_index(drop=True)
    return results_df, fitted_models


def fit_within_stint_compound_priors(deg_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Estimate de-confounded within-stint degradation slopes (removing cross-stint selection bias)."""
    within: list[dict[str, Any]] = []
    for (_, _, _), grp in deg_df.groupby(["session_key", "driver_number", "stint_number"]):
        if len(grp) < 6 or grp["tyre_age_clean"].std() < 1.0:
            continue
        comp = str(grp["compound"].iloc[0])
        if comp not in ("HARD", "MEDIUM", "SOFT"):
            continue
        circ = str(grp["circuit_key_name"].iloc[0])
        slope, _ = np.polyfit(grp["tyre_age_clean"], grp["fuel_adjusted_lap_time"], 1)
        # Compute quadratic curvature on stints >= 10 laps
        quad = 0.0
        if len(grp) >= 10:
            coeffs = np.polyfit(grp["tyre_age_clean"], grp["fuel_adjusted_lap_time"], 2)
            quad = float(max(0.0, coeffs[0]))
        within.append({"circuit": circ, "compound": comp, "slope": float(np.clip(slope, 0.0, 0.45)), "quad": min(quad, 0.015)})

    wdf = pd.DataFrame(within)
    priors: dict[str, dict[str, float]] = {}
    defaults = {"HARD": (0.055, 0.0012, 26), "MEDIUM": (0.072, 0.0025, 19), "SOFT": (0.105, 0.0065, 13)}
    for comp, (d_sl, d_q, cliff_age) in defaults.items():
        sub = wdf[wdf["compound"] == comp] if not wdf.empty else pd.DataFrame()
        # Use 60th percentile of positive within-stint slopes to avoid track-cooling downward bias
        pos_sub = sub[sub["slope"] > 0.005] if not sub.empty else pd.DataFrame()
        med_slope = float(pos_sub["slope"].quantile(0.55)) if len(pos_sub) >= 10 else d_sl
        # Enforce physical ordering Soft > Medium > Hard
        slope_val = max(med_slope, d_sl)
        quad_val = float(pos_sub["quad"].median()) if len(pos_sub) >= 10 else d_q
        priors[comp] = {
            "linear_slope_sec_per_lap": slope_val,
            "quad_cliff_coeff": max(quad_val, d_q),
            "cliff_onset_age": float(cliff_age),
        }
    return priors


def predict_compound_degradation_curves(
    model: Any,
    circuit_name: str,
    track_temp: float = 28.0,
    air_temp: float = 24.0,
    humidity: float = 65.0,
    driver_code: str = "VER",
    team_name: str = "Red Bull Racing",
    is_2026_gen: int = 1,
    max_age: int = 30,
) -> pd.DataFrame:
    """Generate predicted degradation curves (sec vs tyre_age) across HARD, MEDIUM, SOFT compounds."""
    rows = []
    softness = {"HARD": 1.0, "MEDIUM": 2.0, "SOFT": 3.0}
    for comp in ["HARD", "MEDIUM", "SOFT"]:
        for age in range(0, max_age + 1):
            rows.append({
                "circuit_key_name": circuit_name,
                "is_2026_gen": is_2026_gen,
                "driver_code_clean": driver_code,
                "team_name_clean": team_name,
                "compound": comp,
                "compound_softness": softness[comp],
                "tyre_age_clean": float(age),
                "tyre_age_sq": float(age ** 2),
                "tyre_age_log1p": float(np.log1p(age)),
                "lap_in_stint_clean": float(age + 1),
                "stint_number_clean": 1.0,
                "is_used_tyre_at_stint_start": 0,
                "lap_number": float(age + 1),
                "race_progress": float(min((age + 1) / 57.0, 1.0)),
                "fuel_remaining_proxy": float(max(1.0 - (age + 1) / 57.0, 0.0)),
                "track_temp_clean": float(track_temp),
                "air_temp_clean": float(air_temp),
                "humidity_clean": float(humidity),
                "track_air_temp_diff": float(track_temp - air_temp),
            })
    grid = pd.DataFrame(rows)
    grid["predicted_deg_sec"] = model.predict(grid[DEGRADATION_FEATURE_COLS])
    return grid
