"""Regression, classification, calibration, and strategy evaluation metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "medae": np.nan}
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": rmse,
        "r2": float(r2_score(yt, yp)) if len(yt) > 1 else np.nan,
        "medae": float(median_absolute_error(yt, yp)),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return np.nan
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (yp >= lo) & (yp < hi if i < n_bins - 1 else yp <= hi)
        if np.any(in_bin):
            acc = float(np.mean(yt[in_bin]))
            conf = float(np.mean(yp[in_bin]))
            ece += (np.sum(in_bin) / n) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    y_hat = (yp >= threshold).astype(int)
    has_both = len(np.unique(yt)) > 1
    return {
        "precision": float(precision_score(yt, y_hat, zero_division=0)),
        "recall": float(recall_score(yt, y_hat, zero_division=0)),
        "f1": float(f1_score(yt, y_hat, zero_division=0)),
        "roc_auc": float(roc_auc_score(yt, yp)) if has_both else np.nan,
        "pr_auc": float(average_precision_score(yt, yp)) if has_both else np.nan,
        "brier": float(brier_score_loss(yt, yp)),
        "ece": expected_calibration_error(yt, yp),
    }
