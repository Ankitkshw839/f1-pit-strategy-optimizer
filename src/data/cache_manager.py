"""Disk cache and snapshot manager keeping all artifacts and raw payloads on D:."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CacheManager:
    """Manages immutable raw JSON caching, timestamped snapshots, and acquisition manifests."""

    def __init__(self, cache_root: str | Path, metadata_dir: str | Path) -> None:
        self.cache_root = Path(cache_root)
        self.metadata_dir = Path(metadata_dir)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, relative_key: str) -> Path:
        path = self.cache_root / relative_key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def exists(self, relative_key: str) -> bool:
        return (self.cache_root / relative_key).exists()

    def read_json(self, relative_key: str) -> Any | None:
        path = self.cache_root / relative_key
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def write_json(self, relative_key: str, payload: Any) -> Path:
        path = self._safe_path(relative_key)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
        tmp_path.replace(path)
        return path

    def write_snapshot(self, namespace: str, name: str, payload: Any) -> Path:
        """Preserve an immutable historical snapshot of downloaded data (e.g. Qatar 2026)."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snap_dir = self.cache_root / "snapshots" / namespace
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_path = snap_dir / f"{name}_{ts}.json"
        raw_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
        wrapped = {
            "snapshot_utc": ts,
            "sha256_12": digest,
            "payload": payload,
        }
        with snap_path.open("w", encoding="utf-8") as f:
            json.dump(wrapped, f)
        return snap_path

    def update_manifest(self, manifest_name: str, entry: dict[str, Any]) -> Path:
        manifest_path = self.metadata_dir / manifest_name
        existing: dict[str, Any] = {}
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as f:
                existing = json.load(f)
        existing.update(entry)
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, default=str)
        return manifest_path
