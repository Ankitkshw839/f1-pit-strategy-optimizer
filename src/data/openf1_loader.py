"""OpenF1 API client with incremental caching, retry/backoff, and availability checks."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any
import requests

from src.data.cache_manager import CacheManager
from src.utils.logging import get_logger

logger = get_logger("openf1_loader")


class OpenF1Client:
    """Resilient client for https://api.openf1.org/v1 with local JSON caching."""

    def __init__(
        self,
        base_url: str,
        cache: CacheManager,
        timeout_seconds: int = 30,
        max_retries: int = 4,
        rate_limit_delay: float = 0.35,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.rate_limit_delay = rate_limit_delay
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "F1-Pit-Strategy-Optimizer/1.0"})
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self._last_request_ts = time.monotonic()

    def fetch_endpoint(
        self,
        endpoint: str,
        params: dict[str, Any],
        cache_key: str,
        force_refresh: bool = False,
        allow_not_found: bool = True,
    ) -> tuple[list[dict[str, Any]], str]:
        """Fetch an OpenF1 endpoint returning (records, status) where status is 'cached'|'downloaded'|'unavailable'|'error'."""
        if not force_refresh and self.cache.exists(cache_key):
            cached = self.cache.read_json(cache_key)
            if isinstance(cached, list):
                return cached, "cached"

        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_seconds)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        self.cache.write_json(cache_key, data)
                        return data, "downloaded"
                    return [], "error"
                if resp.status_code == 404 and allow_not_found:
                    return [], "unavailable"
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    base_wait = float(retry_after) if retry_after and retry_after.isdigit() else (2.5 * (1.7 ** attempt))
                    wait = min(base_wait, 45.0)
                    logger.warning("OpenF1 %s %s -> HTTP %s; retrying in %.1fs", endpoint, params, resp.status_code, wait)
                    time.sleep(wait)
                    self.rate_limit_delay = min(self.rate_limit_delay + 0.15, 1.5)
                    continue
                logger.error("OpenF1 %s %s -> unexpected HTTP %s", endpoint, params, resp.status_code)
                return [], "error"
            except requests.RequestException as exc:
                wait = (2 ** attempt) * 1.2
                logger.warning("OpenF1 request error (%s): %s; retrying in %.1fs", endpoint, exc, wait)
                time.sleep(wait)

        return [], "error"

    def get_sessions(self, year: int, session_name: str | None = None, force_refresh: bool = False) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"year": year}
        tag = f"sessions_{year}"
        if session_name:
            params["session_name"] = session_name
            tag += f"_{session_name.replace(' ', '_')}"
        data, _ = self.fetch_endpoint("sessions", params, f"openf1/sessions/{tag}.json", force_refresh=force_refresh)
        return data

    def is_session_completed(self, session_meta: dict[str, Any], now_utc: datetime | None = None) -> bool:
        """Check whether a session's scheduled end (or start) is in the past."""
        now = now_utc or datetime.now(timezone.utc)
        end_str = session_meta.get("date_end") or session_meta.get("date_start")
        if not end_str:
            return False
        dt = datetime.fromisoformat(end_str.replace("Z", "+00:00"))
        return dt <= now

    def fetch_session_bundle(
        self,
        session_key: int,
        endpoints: list[str] | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Download or load from cache all endpoints for a single OpenF1 session_key."""
        eps = endpoints or ["laps", "drivers", "stints", "pit", "weather", "race_control", "position", "session_result"]
        bundle: dict[str, Any] = {"session_key": session_key, "statuses": {}, "data": {}}
        # Probe laps first; if a session has no laps (e.g. cancelled session), skip remaining endpoints
        if "laps" in eps:
            laps_rec, laps_st = self.fetch_endpoint(
                "laps",
                {"session_key": session_key},
                f"openf1/session_{session_key}/laps.json",
                force_refresh=force_refresh,
            )
            bundle["statuses"]["laps"] = laps_st
            bundle["data"]["laps"] = laps_rec
            if not laps_rec and laps_st in ("unavailable", "error"):
                return bundle

        for ep in eps:
            if ep == "laps":
                continue
            records, status = self.fetch_endpoint(
                ep,
                {"session_key": session_key},
                f"openf1/session_{session_key}/{ep}.json",
                force_refresh=force_refresh,
            )
            bundle["statuses"][ep] = status
            bundle["data"][ep] = records
        return bundle
