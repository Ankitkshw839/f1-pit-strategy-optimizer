"""Tyre stint alignment and cumulative tyre-age reconstruction."""
from __future__ import annotations

import pandas as pd


STANDARD_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


def attach_stints_to_laps(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Join OpenF1 stint ranges (lap_start..lap_end) onto individual laps without future leakage."""
    if laps.empty:
        return laps.copy()

    out = laps.copy()
    if stints.empty:
        out["stint_number"] = pd.NA
        out["compound"] = "UNKNOWN"
        out["tyre_age_at_start"] = pd.NA
        out["lap_in_stint"] = pd.NA
        out["tyre_age"] = pd.NA
        return out

    st = stints[["session_key", "driver_number", "stint_number", "lap_start", "lap_end", "compound", "tyre_age_at_start"]].copy()
    st = st.dropna(subset=["lap_start", "lap_end"])
    st["lap_start"] = st["lap_start"].astype(int)
    st["lap_end"] = st["lap_end"].astype(int)

    # Expand stint intervals to (session_key, driver_number, lap_number)
    expanded_rows = []
    for row in st.itertuples(index=False):
        if row.lap_end < row.lap_start or row.lap_end - row.lap_start > 120:
            continue
        for lap_n in range(row.lap_start, row.lap_end + 1):
            expanded_rows.append((
                row.session_key,
                row.driver_number,
                lap_n,
                row.stint_number,
                row.lap_start,
                row.compound if row.compound in STANDARD_COMPOUNDS else "UNKNOWN",
                row.tyre_age_at_start,
            ))

    stint_map = pd.DataFrame(
        expanded_rows,
        columns=["session_key", "driver_number", "lap_number", "stint_number", "_stint_lap_start", "compound", "tyre_age_at_start"],
    ).drop_duplicates(subset=["session_key", "driver_number", "lap_number"], keep="last")

    out = out.merge(stint_map, on=["session_key", "driver_number", "lap_number"], how="left")
    out["compound"] = out["compound"].fillna("UNKNOWN")
    out["lap_in_stint"] = (out["lap_number"] - out["_stint_lap_start"] + 1).where(out["_stint_lap_start"].notna())
    # Cumulative completed laps on tyre at start of current lap (0 = brand new tyre on out-lap/first lap)
    out["tyre_age"] = (out["tyre_age_at_start"].fillna(0) + out["lap_in_stint"] - 1).where(out["lap_in_stint"].notna())
    out = out.drop(columns=["_stint_lap_start"])
    return out
