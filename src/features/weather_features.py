"""Weather features strictly causal up to lap start."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and compute causal track/air thermal differential features."""
    out = df.copy()
    out["track_temp_clean"] = pd.to_numeric(out.get("track_temperature", np.nan), errors="coerce")
    out["air_temp_clean"] = pd.to_numeric(out.get("air_temperature", np.nan), errors="coerce")
    out["humidity_clean"] = pd.to_numeric(out.get("humidity", np.nan), errors="coerce")
    out["wind_speed_clean"] = pd.to_numeric(out.get("wind_speed", np.nan), errors="coerce")
    out["rainfall_clean"] = pd.to_numeric(out.get("rainfall", 0.0), errors="coerce").fillna(0.0)
    out["track_air_temp_diff"] = out["track_temp_clean"] - out["air_temp_clean"]
    return out
