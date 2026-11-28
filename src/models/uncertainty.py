"""Uncertainty intervals and calibrated quantile sampling utilities."""
from __future__ import annotations

from typing import Any
import numpy as np


def sample_calibrated_residuals(
    uncertainty_bundle: dict[str, Any],
    compound: str,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample empirical residuals via inverse-CDF interpolation from held-out validation residuals."""
    by_comp = uncertainty_bundle.get("by_compound_quantiles_101", {})
    qs = by_comp.get(compound) or uncertainty_bundle.get("overall_quantiles_101") or [0.0]
    grid = np.linspace(0.0, 1.0, len(qs))
    u = rng.random(size)
    return np.interp(u, grid, np.asarray(qs, dtype=float))
