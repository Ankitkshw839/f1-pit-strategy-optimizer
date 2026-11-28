"""Pit-stop time-loss estimation separating stationary duration, pit-lane transit, and net track loss."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.metrics import compute_regression_metrics


def build_pit_loss_observations(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Compute observed pit-lane duration, stationary stop duration, and net pit-stop time loss vs clean pace."""
    df = laps_df[laps_df["session_name"] == "Race"].sort_values(["session_key", "driver_number", "lap_number"]).copy()
    # Session clean green median pace per lap_number window (using clean laps only)
    clean_pace = (
        df[df["is_clean_green_dry"]]
        .groupby("session_key")["lap_duration"]
        .median()
        .rename("_session_clean_median")
    )
    df = df.merge(clean_pace, on="session_key", how="left")

    # Driver's local pre-pit clean pace (median of previous 3 clean laps before pit-in)
    grp = df.groupby(["session_key", "driver_number"], sort=False)
    df["next_lap_duration"] = grp["lap_duration"].shift(-1)
    df["next_is_pit_out"] = grp["is_pit_out_lap"].shift(-1).fillna(False)
    df["next_track_status"] = grp["track_status"].shift(-1).fillna("GREEN")
    df["prev_clean_pace"] = grp["lap_duration"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).median())

    pits = df[df["is_pit_in_lap"] & df["pit_duration"].notna()].copy()
    pits = pits[(pits["pit_duration"] > 12.0) & (pits["pit_duration"] < 55.0)].copy()

    # Net pit loss = (in_lap + out_lap) - 2 * reference_pace (avoiding double counting pit_duration!)
    ref_pace = pits["prev_clean_pace"].fillna(pits["_session_clean_median"])
    pits["reference_green_pace"] = ref_pace
    pits["pit_lane_transit_duration"] = np.where(
        pits["stop_duration"].notna(),
        pits["pit_duration"] - pits["stop_duration"],
        pits["pit_duration"] - 2.6,
    )
    pits["net_pit_loss_sec"] = (pits["lap_duration"] + pits["next_lap_duration"]) - (2.0 * ref_pace)
    # Filter plausible net pit loss (10s to 45s) to exclude crash-repair / red-flag stops
    pits["is_valid_net_loss"] = (
        pits["next_lap_duration"].notna()
        & (pits["net_pit_loss_sec"] >= 8.0)
        & (pits["net_pit_loss_sec"] <= 45.0)
        & (pits["track_status"] == "GREEN")
        & (pits["next_track_status"] == "GREEN")
    )
    return pits


class CircuitEmpiricalPitLossModel:
    """Transparent empirical circuit-level pit-loss estimator with SC/VSC discounts."""

    def fit(self, df: pd.DataFrame, target_col: str = "net_pit_loss_sec") -> "CircuitEmpiricalPitLossModel":
        valid = df[df["is_valid_net_loss"]].copy() if target_col == "net_pit_loss_sec" else df.copy()
        self.global_median_ = float(valid[target_col].median()) if not valid.empty else 23.0
        self.circuit_medians_ = valid.groupby("circuit_short_name")[target_col].median().to_dict()
        self.circuit_stds_ = valid.groupby("circuit_short_name")[target_col].std().fillna(1.2).to_dict()
        self.circuit_lane_medians_ = df.groupby("circuit_short_name")["pit_duration"].median().to_dict()
        # Filter out penalty / front-wing-change outliers (> 8s) for clean stationary tyre-change estimate
        clean_stops = df[(df["stop_duration"].notna()) & (df["stop_duration"] >= 1.5) & (df["stop_duration"] <= 8.0)]
        self.circuit_stop_medians_ = clean_stops.groupby("circuit_short_name")["stop_duration"].median().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([
            self.circuit_medians_.get(str(c), self.global_median_)
            for c in df["circuit_short_name"]
        ], dtype=float)

    def estimate_circuit_profile(self, circuit_short_name: str, sc_discount: float = 0.48, vsc_discount: float = 0.65) -> dict[str, float]:
        green_net = float(self.circuit_medians_.get(circuit_short_name, self.global_median_))
        lane = float(self.circuit_lane_medians_.get(circuit_short_name, 26.0))
        stop = float(self.circuit_stop_medians_.get(circuit_short_name, 2.7))
        std = float(self.circuit_stds_.get(circuit_short_name, 1.2))
        return {
            "circuit": circuit_short_name,
            "stationary_stop_sec": stop,
            "pit_lane_transit_sec": max(lane - stop, 10.0),
            "total_pit_lane_duration_sec": lane,
            "green_net_pit_loss_sec": green_net,
            "vsc_net_pit_loss_sec": green_net * vsc_discount,
            "sc_net_pit_loss_sec": green_net * sc_discount,
            "net_loss_std_sec": std,
        }


def evaluate_pit_loss_models(
    train_pits: pd.DataFrame,
    test_pits: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare empirical and regression pit-loss models on held-out green pit stops."""
    tr = train_pits[train_pits["is_valid_net_loss"]].copy()
    te = test_pits[test_pits["is_valid_net_loss"]].copy()
    feats = ["circuit_short_name", "lap_number", "stint_number", "track_temperature"]
    for c in ("lap_number", "stint_number", "track_temperature"):
        tr[c] = pd.to_numeric(tr.get(c, np.nan), errors="coerce")
        te[c] = pd.to_numeric(te.get(c, np.nan), errors="coerce")

    y_tr = tr["net_pit_loss_sec"].to_numpy(dtype=float)
    y_te = te["net_pit_loss_sec"].to_numpy(dtype=float)

    emp = CircuitEmpiricalPitLossModel().fit(tr)
    prep = lambda: ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["lap_number", "stint_number", "track_temperature"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["circuit_short_name"]),
    ])

    models = {
        "circuit_empirical_median": emp,
        "ridge_regression": Pipeline([("prep", prep()), ("reg", Ridge(alpha=5.0, random_state=seed))]),
        "random_forest": Pipeline([("prep", prep()), ("reg", RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=5, random_state=seed))]),
        "gradient_boosting": Pipeline([("prep", prep()), ("reg", GradientBoostingRegressor(n_estimators=120, max_depth=3, random_state=seed))]),
    }

    rows = []
    for name, m in models.items():
        if name != "circuit_empirical_median":
            m.fit(tr[feats], y_tr)
            pred_te = m.predict(te[feats])
        else:
            pred_te = m.predict(te)
        metrics = compute_regression_metrics(y_te, pred_te)
        rows.append({"model": name, **metrics})

    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True), models
