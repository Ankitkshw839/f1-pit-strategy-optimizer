"""Race-level holdout, leave-one-circuit-out, and Lusail-specific evaluation splits."""
from __future__ import annotations

from typing import Iterator
import pandas as pd


def iter_leave_one_circuit_out(df: pd.DataFrame, target_circuits: list[str] | None = None) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield (circuit_name, train_df, test_df) holding out entire circuits."""
    circuits = target_circuits or sorted(df["circuit_key_name"].dropna().unique().tolist())
    for c in circuits:
        test_df = df[df["circuit_key_name"] == c].copy()
        train_df = df[df["circuit_key_name"] != c].copy()
        if not test_df.empty and not train_df.empty:
            yield c, train_df, test_df


def qatar_circuit_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out all Lusail/Qatar races as circuit-specific test set."""
    is_lusail = df["circuit_key_name"].str.contains("Lusail", case=False, na=False)
    return df[~is_lusail].copy(), df[is_lusail].copy()
