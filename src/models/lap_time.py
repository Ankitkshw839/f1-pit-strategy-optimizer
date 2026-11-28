"""Lap-time prediction models and multi-horizon recursive rollout evaluation (1, 3, 5, full stint)."""
from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from src.evaluation.metrics import compute_regression_metrics
from src.features.feature_pipeline import LAP_TIME_FEATURE_COLS
from src.models.baseline import RollingPaceBaseline
from src.models.preprocessing_utils import build_tabular_preprocessor


def make_lap_time_candidates(df_sample: pd.DataFrame, seed: int = 42, n_jobs: int = 8) -> dict[str, Any]:
    """Build candidate pipelines for causal lap-time prediction."""
    prep_lin = lambda: build_tabular_preprocessor(df_sample, LAP_TIME_FEATURE_COLS, tree_mode=False)
    prep_tree = lambda: build_tabular_preprocessor(df_sample, LAP_TIME_FEATURE_COLS, tree_mode=True)

    return {
        "rolling_median_baseline": RollingPaceBaseline(),
        "linear_regression": Pipeline([("prep", prep_lin()), ("reg", LinearRegression())]),
        "ridge_regression": Pipeline([("prep", prep_lin()), ("reg", Ridge(alpha=15.0, random_state=seed))]),
        "random_forest": Pipeline([
            ("prep", prep_tree()),
            ("reg", RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=8, n_jobs=n_jobs, random_state=seed)),
        ]),
        "extra_trees": Pipeline([
            ("prep", prep_tree()),
            ("reg", ExtraTreesRegressor(n_estimators=150, max_depth=14, min_samples_leaf=8, n_jobs=n_jobs, random_state=seed)),
        ]),
        "xgboost": Pipeline([
            ("prep", prep_tree()),
            ("reg", XGBRegressor(n_estimators=320, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, n_jobs=n_jobs, random_state=seed)),
        ]),
        "catboost": Pipeline([
            ("prep", prep_tree()),
            ("reg", CatBoostRegressor(iterations=350, depth=6, learning_rate=0.05, random_seed=seed, verbose=0, thread_count=n_jobs)),
        ]),
        "lightgbm": Pipeline([
            ("prep", prep_tree()),
            ("reg", LGBMRegressor(n_estimators=320, max_depth=7, learning_rate=0.05, num_leaves=31, n_jobs=n_jobs, random_state=seed, verbose=-1)),
        ]),
    }


def evaluate_lap_time_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
    n_jobs: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train and evaluate 1-step lap-time predictors strictly on chronological splits."""
    X_tr = train_df[LAP_TIME_FEATURE_COLS].copy()
    y_tr = train_df["lap_duration"].to_numpy(dtype=float)
    X_va = val_df[LAP_TIME_FEATURE_COLS].copy() if not val_df.empty else X_tr
    y_va = val_df["lap_duration"].to_numpy(dtype=float) if not val_df.empty else y_tr
    X_te = test_df[LAP_TIME_FEATURE_COLS].copy()
    y_te = test_df["lap_duration"].to_numpy(dtype=float)

    candidates = make_lap_time_candidates(X_tr, seed=seed, n_jobs=n_jobs)
    records = []
    fitted: dict[str, Any] = {}

    for name, est in candidates.items():
        t0 = time.perf_counter()
        if isinstance(est, RollingPaceBaseline):
            est.fit(X_tr, y_tr)
        elif sample_weight is not None and isinstance(est, Pipeline):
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
        records.append({
            "model": name,
            "train_mae": tr_m["mae"],
            "val_mae": va_m["mae"],
            "test_mae": te_m["mae"],
            "test_rmse": te_m["rmse"],
            "test_r2": te_m["r2"],
            "test_medae": te_m["medae"],
            "overfit_gap_mae": te_m["mae"] - tr_m["mae"],
            "train_time_s": train_sec,
            "inference_ms_per_1k": inf_ms * 1000.0,
        })
        fitted[name] = est

    return pd.DataFrame(records).sort_values("test_mae").reset_index(drop=True), fitted


def evaluate_multi_horizon_rollout(
    model: Any,
    test_df: pd.DataFrame,
    horizons: list[int] = [1, 3, 5, 10],
    max_stints: int = 100,
) -> pd.DataFrame:
    """Evaluate recursive multi-step stint prediction accuracy at horizons H=1, 3, 5, 10+ laps using batched steps."""
    clean = test_df[test_df["is_clean_green_dry"]].sort_values(["session_key", "driver_number", "lap_number"]).copy()
    stint_groups = [
        grp.sort_values("lap_number").reset_index(drop=True)
        for _, grp in clean.groupby(["session_key", "driver_number", "stint_number"])
        if len(grp) >= 4
    ][:max_stints]

    if not stint_groups:
        return pd.DataFrame(columns=["horizon", "n_samples", "mae_sec", "medae_sec"])

    horizon_errors: dict[int, list[float]] = {h: [] for h in horizons}
    histories = [
        [
            float(g.loc[0, "prev3_lap_duration"]) if pd.notna(g.loc[0, "prev3_lap_duration"]) else float(g.loc[0, "lap_duration"]),
            float(g.loc[0, "prev2_lap_duration"]) if pd.notna(g.loc[0, "prev2_lap_duration"]) else float(g.loc[0, "lap_duration"]),
            float(g.loc[0, "lap_duration"]),
        ]
        for g in stint_groups
    ]
    cum_preds = np.zeros(len(stint_groups), dtype=float)
    cum_trues = np.zeros(len(stint_groups), dtype=float)
    max_len = max(len(g) for g in stint_groups)

    for step in range(1, max_len):
        active_idx = [i for i, g in enumerate(stint_groups) if step < len(g)]
        if not active_idx:
            break
        batch_rows = []
        for i in active_idx:
            row = stint_groups[i].loc[step, LAP_TIME_FEATURE_COLS].copy()
            h = histories[i]
            row["prev_lap_duration"] = h[-1]
            row["prev2_lap_duration"] = h[-2]
            row["prev3_lap_duration"] = h[-3]
            row["rolling_3_lap_mean"] = float(np.mean(h[-3:]))
            row["rolling_5_lap_median"] = float(np.median(h[-5:]))
            row["recent_pace_trend"] = h[-1] - h[-3]
            if pd.notna(row["causal_session_pace_ref"]):
                row["prev_lap_delta_to_session"] = h[-1] - float(row["causal_session_pace_ref"])
            batch_rows.append(row)

        batch_df = pd.DataFrame(batch_rows, columns=LAP_TIME_FEATURE_COLS)
        preds = np.asarray(model.predict(batch_df), dtype=float)
        for pos, i in enumerate(active_idx):
            pred_lap = float(preds[pos])
            true_lap = float(stint_groups[i].loc[step, "lap_duration"])
            histories[i].append(pred_lap)
            cum_preds[i] += pred_lap
            cum_trues[i] += true_lap
            if step in horizon_errors:
                horizon_errors[step].append(abs(pred_lap - true_lap))

    stint_total_errors = np.abs(cum_preds - cum_trues)
    rows = []
    for h in horizons:
        errs = horizon_errors[h]
        rows.append({
            "horizon": f"{h}_laps",
            "n_samples": len(errs),
            "mae_sec": float(np.mean(errs)) if errs else np.nan,
            "medae_sec": float(np.median(errs)) if errs else np.nan,
        })
    rows.append({
        "horizon": "full_remaining_stint_total",
        "n_samples": len(stint_total_errors),
        "mae_sec": float(np.mean(stint_total_errors)) if len(stint_total_errors) else np.nan,
        "medae_sec": float(np.median(stint_total_errors)) if len(stint_total_errors) else np.nan,
    })
    return pd.DataFrame(rows)
