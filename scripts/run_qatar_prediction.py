"""CLI entry point for 2026 Qatar GP Pre-Race Strategy Optimization (10,000 Monte Carlo runs)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.strategy.qatar_2026_pipeline import run_qatar_2026_analysis

if __name__ == "__main__":
    res = run_qatar_2026_analysis(n_sims=10000, max_drivers=10)
    print("\n=== QATAR 2026 PRE-RACE RECOMMENDATIONS ===")
    print(res["summary_df"].to_string(index=False))
    if res["driver_summaries"]:
        print("\n--- Lead Driver Detailed Output ---")
        print(res["driver_summaries"][0]["full_recommendation"]["formatted_text"])
