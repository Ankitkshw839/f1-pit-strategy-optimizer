"""FastF1 wrapper with credential awareness and disk cache on D:."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import fastf1
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger("fastf1_loader")


class FastF1Loader:
    """Provides FastF1 schedule verification and authenticated session loading when F1 credentials exist."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.configure(cache_dir=str(self.cache_dir))

    @staticmethod
    def has_f1_credentials() -> bool:
        return bool(os.getenv("F1_USERNAME") and os.getenv("F1_PASSWORD"))

    def get_event_schedule(self, year: int) -> pd.DataFrame:
        return fastf1.get_event_schedule(year, include_testing=False)

    def try_load_session(self, year: int, gp: str | int, session_identifier: str) -> dict[str, Any]:
        """Attempt FastF1 session load only when F1 credentials are configured, avoiding silent auth errors."""
        if not self.has_f1_credentials():
            return {
                "available": False,
                "reason": "FastF1 F1 live-timing static archive requires F1_USERNAME/F1_PASSWORD in FastF1 3.9+; using OpenF1/Jolpica fallback.",
            }
        try:
            sess = fastf1.get_session(year, gp, session_identifier)
            sess.load(laps=True, telemetry=False, weather=True, messages=True)
            return {
                "available": True,
                "laps": sess.laps,
                "weather": sess.weather_data,
                "messages": sess.race_control_messages,
                "results": sess.results,
            }
        except Exception as exc:
            logger.warning("FastF1 load failed for %s %s %s: %s", year, gp, session_identifier, exc)
            return {"available": False, "reason": str(exc)}
