"""Residual uncertainty calibration and empirical quantile diagnostics."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def fit_residual_uncertainty_model(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute calibrated empirical residual distributions (by compound & overall) for Monte Carlo sampling."""
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    # Clip extreme 0.5% tails to prevent corrupted sensor anomalies from blowing up MC variance
    lo, hi = np.quantile(residuals, [0.005, 0.995]) if len(residuals) > 20 else (-3.0, 3.0)
    trimmed = residuals[(residuals >= lo) & (residuals <= hi)]

    by_compound: dict[str, list[float]] = {}
    if "compound" in df.columns:
        work = pd.DataFrame({"compound": df["compound"].values, "res": np.asarray(y_true) - np.asarray(y_pred)})
        work = work[np.isfinite(work["res"]) & (work["res"] >= lo) & (work["res"] <= hi)]
        for comp, grp in work.groupby("compound"):
            if len(grp) >= 30:
                # Store quantile grid (101 points) for compact, fast inverse-CDF sampling in MC
                qs = np.linspace(0.0, 1.0, 101)
                by_compound[str(comp)] = np.quantile(grp["res"].to_numpy(), qs).tolist()

    overall_qs = np.quantile(trimmed, np.linspace(0.0, 1.0, 101)).tolist() if len(trimmed) > 0 else [0.0]
    return {
        "overall_std": float(np.std(trimmed)) if len(trimmed) > 0 else 0.45,
        "overall_iqr": float(np.quantile(trimmed, 0.75) - np.quantile(trimmed, 0.25)) if len(trimmed) > 0 else 0.55,
        "overall_quantiles_101": overall_qs,
        "by_compound_quantiles_101": by_compound,
    }
