"""Tyre compound, cumulative tyre age, and compound-interaction features (causal only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPOUND_SOFTNESS = {
    "SOFT": 3.0,
    "MEDIUM": 2.0,
    "HARD": 1.0,
    "INTERMEDIATE": 4.0,
    "WET": 5.0,
}


def add_tyre_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal tyre age, nonlinear age terms, and compound softness encoding."""
    out = df.copy()
    age = pd.to_numeric(out["tyre_age"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["tyre_age_clean"] = age
    out["tyre_age_sq"] = age ** 2
    out["tyre_age_log1p"] = np.log1p(age)
    out["lap_in_stint_clean"] = pd.to_numeric(out.get("lap_in_stint", 1), errors="coerce").fillna(1.0).clip(lower=1.0)
    out["compound_softness"] = out["compound"].map(COMPOUND_SOFTNESS).fillna(2.0)
    out["stint_number_clean"] = pd.to_numeric(out.get("stint_number", 1), errors="coerce").fillna(1.0)
    out["is_used_tyre_at_stint_start"] = (pd.to_numeric(out.get("tyre_age_at_start", 0), errors="coerce").fillna(0.0) > 0).astype(int)
    return out
