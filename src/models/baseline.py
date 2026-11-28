"""Simple, interpretable baseline models for degradation, lap time, pit loss, and safety car."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class CompoundLinearDegradationBaseline(BaseEstimator, RegressorMixin):
    """Per-compound OLS linear slope of fuel-adjusted degradation delta vs tyre_age."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None):
        df = pd.DataFrame({
            "compound": X["compound"].astype(str).values,
            "age": pd.to_numeric(X["tyre_age_clean"], errors="coerce").fillna(0.0).values,
            "y": np.asarray(y, dtype=float),
        })
        self.slopes_: dict[str, tuple[float, float]] = {}
        for comp, grp in df.groupby("compound"):
            if len(grp) >= 10 and grp["age"].std() > 1e-6:
                slope, intercept = np.polyfit(grp["age"], grp["y"], 1)
            else:
                slope, intercept = 0.04, 0.0
            self.slopes_[str(comp)] = (float(intercept), float(slope))
        self.global_slope_ = (0.0, float(np.nanmedian(df["y"])) if len(df) else 0.0)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        comps = X["compound"].astype(str).values
        ages = pd.to_numeric(X["tyre_age_clean"], errors="coerce").fillna(0.0).values
        preds = np.empty(len(ages), dtype=float)
        for i, (c, a) in enumerate(zip(comps, ages)):
            b, m = self.slopes_.get(c, (0.0, 0.04))
            preds[i] = b + m * a
        return preds


class RollingPaceBaseline(BaseEstimator, RegressorMixin):
    """Predicts next lap time using causal rolling 3-lap mean (or causal session reference fallback)."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None):
        self.fallback_median_ = float(np.nanmedian(y)) if len(y) else 90.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p = pd.to_numeric(X.get("rolling_3_lap_mean", np.nan), errors="coerce")
        p = p.fillna(pd.to_numeric(X.get("prev_lap_duration", np.nan), errors="coerce"))
        p = p.fillna(pd.to_numeric(X.get("causal_session_pace_ref", np.nan), errors="coerce"))
        return p.fillna(self.fallback_median_).to_numpy(dtype=float)
