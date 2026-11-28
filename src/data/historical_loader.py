"""Jolpica-F1 (Ergast-compatible) historical loader for 2018-2026 schedules, results, qualifying, and pit stops."""
from __future__ import annotations

import time
from typing import Any
import requests

from src.data.cache_manager import CacheManager
from src.utils.logging import get_logger

logger = get_logger("historical_loader")


class JolpicaClient:
    """Resilient cached client for https://api.jolpi.ca/ergast/f1."""

    def __init__(
        self,
        base_url: str,
        cache: CacheManager,
        timeout_seconds: int = 30,
        max_retries: int = 4,
        rate_limit_delay: float = 0.45,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.rate_limit_delay = rate_limit_delay
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "F1-Pit-Strategy-Optimizer/1.0"})
        self._last_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_ts
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self._last_ts = time.monotonic()

    def fetch_json(self, path: str, cache_key: str, force_refresh: bool = False) -> dict[str, Any] | None:
        if not force_refresh and self.cache.exists(cache_key):
            return self.cache.read_json(cache_key)

        url = f"{self.base_url}/{path.lstrip('/')}"
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=self.timeout_seconds)
                if resp.status_code == 200:
                    data = resp.json()
                    self.cache.write_json(cache_key, data)
                    return data
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504, 520, 522, 524):
                    time.sleep((2 ** attempt) * 1.2)
                    continue
                logger.warning("Jolpica %s -> HTTP %s", path, resp.status_code)
                return None
            except requests.RequestException as exc:
                logger.warning("Jolpica error (%s): %s", path, exc)
                time.sleep((2 ** attempt) * 1.2)
        return None

    def fetch_paginated_races(self, year: int, resource: str, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch paginated Jolpica MRData RaceTable entries (e.g. results, qualifying)."""
        cache_key = f"jolpica/{year}/{resource}_all.json"
        if self.cache.exists(cache_key):
            cached = self.cache.read_json(cache_key)
            if isinstance(cached, list):
                return cached

        all_races: dict[str, dict[str, Any]] = {}
        offset = 0
        total = None
        while total is None or offset < total:
            data = self.fetch_json(
                f"{year}/{resource}.json?limit={limit}&offset={offset}",
                f"jolpica/{year}/{resource}_off{offset}.json",
            )
            if not data or "MRData" not in data:
                break
            mr = data["MRData"]
            total = int(mr.get("total", 0))
            races = mr.get("RaceTable", {}).get("Races", [])
            if not races:
                break
            for r in races:
                rnd = str(r.get("round"))
                if rnd not in all_races:
                    all_races[rnd] = r
                else:
                    # Merge list fields such as Results / QualifyingResults / PitStops
                    for key in ("Results", "QualifyingResults", "PitStops"):
                        if key in r:
                            all_races[rnd].setdefault(key, []).extend(r[key])
            offset += limit

        merged = sorted(all_races.values(), key=lambda x: int(x.get("round", 0)))
        self.cache.write_json(cache_key, merged)
        return merged

    def get_schedule(self, year: int) -> list[dict[str, Any]]:
        data = self.fetch_json(f"{year}.json?limit=100", f"jolpica/{year}/schedule.json")
        if not data:
            return []
        return data.get("MRData", {}).get("RaceTable", {}).get("Races", [])

    def get_round_pitstops(self, year: int, round_num: int) -> list[dict[str, Any]]:
        data = self.fetch_json(
            f"{year}/{round_num}/pitstops.json?limit=200",
            f"jolpica/{year}/round_{round_num}_pitstops.json",
        )
        if not data:
            return []
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return []
        return races[0].get("PitStops", [])
