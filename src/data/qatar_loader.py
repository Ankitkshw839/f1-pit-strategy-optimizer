"""Availability-aware ingestion pipeline for the 2026 Qatar Grand Prix."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd

from src.data.cache_manager import CacheManager
from src.data.openf1_loader import OpenF1Client
from src.utils.logging import get_logger

logger = get_logger("qatar_loader")


class Qatar2026Loader:
    """Discovers, caches, snapshots, and inspects all available 2026 Qatar GP sessions."""

    def __init__(self, openf1: OpenF1Client, cache: CacheManager, qatar_cfg: dict[str, Any]) -> None:
        self.openf1 = openf1
        self.cache = cache
        self.qatar_cfg = qatar_cfg

    def ingest_available_sessions(
        self,
        recheck_missing: bool = True,
        decision_cutoff_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Check FP1, FP2, FP3, Qualifying, and Race; download completed sessions and skip unavailable ones."""
        now_utc = decision_cutoff_utc or datetime.now(timezone.utc)
        sessions_cfg = self.qatar_cfg["event"]["sessions"]
        report: dict[str, Any] = {
            "checked_at_utc": now_utc.isoformat(),
            "meeting_key": self.qatar_cfg["event"]["meeting_key"],
            "sessions": {},
        }

        for session_label, meta in sessions_cfg.items():
            sk = int(meta["session_key"])
            start_dt = datetime.fromisoformat(meta["date_start"])
            if start_dt > now_utc:
                report["sessions"][session_label] = {
                    "session_key": sk,
                    "status": "not_started",
                    "scheduled_start_utc": meta["date_start"],
                    "laps_count": 0,
                }
                continue

            # For sessions whose start is in the past, query OpenF1 (refreshing if previously missing)
            bundle = self.openf1.fetch_session_bundle(
                sk,
                endpoints=["drivers", "laps", "stints", "pit", "weather", "race_control"],
                force_refresh=recheck_missing,
            )
            laps = bundle["data"].get("laps", [])
            stints = bundle["data"].get("stints", [])
            weather = bundle["data"].get("weather", [])
            rc = bundle["data"].get("race_control", [])
            drivers = bundle["data"].get("drivers", [])

            if laps:
                status = "available"
                self.cache.write_snapshot(
                    "qatar_2026",
                    f"{session_label}_sk{sk}",
                    {
                        "session_label": session_label,
                        "session_key": sk,
                        "drivers_count": len(drivers),
                        "laps": laps,
                        "stints": stints,
                        "weather": weather,
                        "race_control": rc,
                    },
                )
            else:
                status = "unavailable_or_pending"

            report["sessions"][session_label] = {
                "session_key": sk,
                "status": status,
                "scheduled_start_utc": meta["date_start"],
                "drivers_count": len(drivers),
                "laps_count": len(laps),
                "stints_count": len(stints),
                "weather_count": len(weather),
                "race_control_count": len(rc),
                "endpoint_statuses": bundle["statuses"],
            }
            logger.info("Qatar 2026 %s (sk=%s): status=%s, laps=%d, stints=%d", session_label, sk, status, len(laps), len(stints))

        self.cache.update_manifest("qatar_2026_availability.json", report)
        return report

    def load_session_frames(self, session_label: str) -> dict[str, pd.DataFrame]:
        """Load cached OpenF1 tables for a Qatar 2026 session as DataFrames."""
        sk = int(self.qatar_cfg["event"]["sessions"][session_label]["session_key"])
        frames: dict[str, pd.DataFrame] = {}
        for ep in ["drivers", "laps", "stints", "pit", "weather", "race_control"]:
            payload = self.cache.read_json(f"openf1/session_{sk}/{ep}.json")
            frames[ep] = pd.DataFrame(payload) if isinstance(payload, list) else pd.DataFrame()
        return frames
