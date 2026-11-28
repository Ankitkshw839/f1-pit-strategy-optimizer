"""Missing value profiling and strictly causal imputation utilities."""
from __future__ import annotations

import pandas as pd


def compute_missing_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages per column."""
    if df.empty:
        return pd.DataFrame(columns=["column", "missing_count", "missing_pct"])
    total = len(df)
    rows = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        rows.append({
            "column": col,
            "missing_count": miss,
            "missing_pct": round(100.0 * miss / total, 3),
        })
    return pd.DataFrame(rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)
