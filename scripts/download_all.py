"""CLI entry point to download and cache all historical and 2026 Qatar GP datasets."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.download import run_acquisition

if __name__ == "__main__":
    summary = run_acquisition()
    print("Download complete:", summary["table_row_counts"], summary["jolpica_row_counts"])
