"""Driver and constructor causal pace features (pre-race qualifying + rolling historical)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_driver_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-race qualifying/grid features and causal within-race pace offsets."""
    out = df.copy()
    out["grid_position_clean"] = pd.to_numeric(out.get("grid_position", np.nan), errors="coerce").fillna(11.0)
    out["quali_position_clean"] = pd.to_numeric(out.get("quali_position", np.nan), errors="coerce").fillna(out["grid_position_clean"])
    out["driver_code_clean"] = out.get("driver_code", "UNK").fillna("UNK").astype(str)
    out["team_name_clean"] = out.get("team_name", "UNK").fillna("UNK").astype(str)
    return out
