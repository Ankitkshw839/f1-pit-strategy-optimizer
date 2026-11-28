"""Strictly chronological race-level data splitting (never splits laps from the same race)."""
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_sessions: set[int]
    val_sessions: set[int]
    test_sessions: set[int]


def chronological_race_split(
    df: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    exclude_circuits: set[str] | None = None,
) -> TemporalSplit:
    """Split a dataset strictly by race session chronological order."""
    work = df.copy()
    if exclude_circuits:
        work = work[~work["circuit_key_name"].isin(exclude_circuits)].copy()

    sessions = (
        work[["session_key", "season", "date_start_session"]]
        .drop_duplicates("session_key")
        .sort_values(["season", "date_start_session", "session_key"])
        .reset_index(drop=True)
    )
    n = len(sessions)
    if n < 5:
        raise ValueError(f"Need at least 5 race sessions for chronological split, got {n}")

    n_test = max(1, int(round(n * test_fraction)))
    n_val = max(1, int(round(n * val_fraction)))
    n_train = n - n_val - n_test
    if n_train < 2:
        raise ValueError("Insufficient training sessions after val/test split")

    train_sk = set(sessions.iloc[:n_train]["session_key"].astype(int))
    val_sk = set(sessions.iloc[n_train:n_train + n_val]["session_key"].astype(int))
    test_sk = set(sessions.iloc[n_train + n_val:]["session_key"].astype(int))

    return TemporalSplit(
        train_df=work[work["session_key"].isin(train_sk)].copy(),
        val_df=work[work["session_key"].isin(val_sk)].copy(),
        test_df=work[work["session_key"].isin(test_sk)].copy(),
        train_sessions=train_sk,
        val_sessions=val_sk,
        test_sessions=test_sk,
    )


def season_filtered_split(
    df: pd.DataFrame,
    train_years: list[int],
    test_years: list[int],
    val_fraction_of_train: float = 0.15,
) -> TemporalSplit:
    """Split by explicit training seasons and later test seasons, holding out chronological tail of train as val."""
    train_pool = df[df["season"].isin(train_years)].copy()
    test_df = df[df["season"].isin(test_years)].copy()

    sessions = (
        train_pool[["session_key", "season", "date_start_session"]]
        .drop_duplicates("session_key")
        .sort_values(["season", "date_start_session", "session_key"])
        .reset_index(drop=True)
    )
    n = len(sessions)
    n_val = max(1, int(round(n * val_fraction_of_train))) if n >= 4 else 0
    train_sk = set(sessions.iloc[: n - n_val]["session_key"].astype(int))
    val_sk = set(sessions.iloc[n - n_val :]["session_key"].astype(int)) if n_val > 0 else set()
    test_sk = set(test_df["session_key"].astype(int))

    return TemporalSplit(
        train_df=train_pool[train_pool["session_key"].isin(train_sk)].copy(),
        val_df=train_pool[train_pool["session_key"].isin(val_sk)].copy(),
        test_df=test_df,
        train_sessions=train_sk,
        val_sessions=val_sk,
        test_sessions=test_sk,
    )
