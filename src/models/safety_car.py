"""Probabilistic Safety Car, Virtual Safety Car, Red Flag, and Rain event models."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.metrics import compute_classification_metrics


class CircuitSmoothedSCModel:
    """Empirical Bayes Beta-Binomial circuit-level Safety Car / VSC probability model."""

    def __init__(self, target_col: str = "had_safety_car", prior_strength: float = 2.0) -> None:
        self.target_col = target_col
        self.prior_strength = prior_strength

    def fit(self, df: pd.DataFrame) -> "CircuitSmoothedSCModel":
        y = df[self.target_col].astype(int)
        self.global_rate_ = float(y.mean()) if len(y) else 0.45
        alpha0 = self.global_rate_ * self.prior_strength
        beta0 = (1.0 - self.global_rate_) * self.prior_strength
        self.circuit_probs_: dict[str, float] = {}
        for circ, grp in df.groupby("circuit_short_name"):
            k = float(grp[self.target_col].sum())
            n = float(len(grp))
            self.circuit_probs_[str(circ)] = (alpha0 + k) / (alpha0 + beta0 + n)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = np.array([self.circuit_probs_.get(str(c), self.global_rate_) for c in df["circuit_short_name"]], dtype=float)
        return np.column_stack([1.0 - p, p])


def evaluate_safety_car_models(
    train_races: pd.DataFrame,
    test_races: pd.DataFrame,
    target_col: str = "had_safety_car",
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare empirical Bayesian circuit priors and classifiers on race-level SC/VSC outcomes."""
    feats = ["circuit_short_name", "total_race_laps_max", "mean_track_temp", "mean_air_temp", "had_rain"]
    tr = train_races.copy()
    te = test_races.copy()
    tr["had_rain"] = tr["had_rain"].astype(int)
    te["had_rain"] = te["had_rain"].astype(int)
    y_tr = tr[target_col].astype(int).to_numpy()
    y_te = te[target_col].astype(int).to_numpy()

    prep = lambda: ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["total_race_laps_max", "mean_track_temp", "mean_air_temp", "had_rain"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["circuit_short_name"]),
    ])

    models: dict[str, Any] = {
        "circuit_bayesian_prior": CircuitSmoothedSCModel(target_col=target_col, prior_strength=2.0).fit(tr),
        "logistic_regression": Pipeline([("prep", prep()), ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed))]),
        "random_forest": Pipeline([("prep", prep()), ("clf", RandomForestClassifier(n_estimators=150, max_depth=4, min_samples_leaf=3, random_state=seed))]),
        "gradient_boosting": Pipeline([("prep", prep()), ("clf", GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=seed))]),
    }

    rows = []
    for name, m in models.items():
        if name != "circuit_bayesian_prior":
            m.fit(tr[feats], y_tr)
            prob = m.predict_proba(te[feats])[:, 1]
        else:
            prob = m.predict_proba(te)[:, 1]
        metrics = compute_classification_metrics(y_te, prob)
        rows.append({"model": name, "n_test_races": len(y_te), "test_positive_rate": float(np.mean(y_te)), **metrics})

    return pd.DataFrame(rows).sort_values("brier").reset_index(drop=True), models
