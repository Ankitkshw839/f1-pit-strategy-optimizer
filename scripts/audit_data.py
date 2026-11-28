"""CLI entry point to clean raw data and produce the Phase 3 Data Quality Audit."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.cleaning import run_cleaning_and_audit

if __name__ == "__main__":
    stats = run_cleaning_and_audit()
    print("Audit complete:", {k: stats[k] for k in ("raw_laps_rows", "processed_laps_rows", "clean_green_dry_race_laps", "race_sessions_count")})
