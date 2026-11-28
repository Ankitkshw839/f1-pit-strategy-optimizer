"""Circuit-level physical and historical baseline features."""
from __future__ import annotations

import pandas as pd


def add_circuit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach circuit identifier and race-phase / track-evolution proxies."""
    out = df.copy()
    out["circuit_key_name"] = out.get("circuit_short_name", "Unknown").fillna("Unknown").astype(str)
    out["season_era"] = out["season"].apply(lambda y: "2026_gen" if int(y) >= 2026 else "2022_2025_ground_effect")
    out["is_2026_gen"] = (out["season"] >= 2026).astype(int)
    return out
