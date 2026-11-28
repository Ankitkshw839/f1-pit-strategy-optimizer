"""Versioned model registry that preserves prior best models without silent overwrite."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib


class ModelRegistry:
    """Saves versioned model bundles alongside metadata and preserves historical versions."""

    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.versions_dir = self.models_dir / "versions"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)

    def save_model(self, name: str, estimator: Any, metadata: dict[str, Any]) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        latest_path = self.models_dir / f"{name}.joblib"
        latest_meta_path = self.models_dir / f"{name}_meta.json"

        # Archive previous best before updating latest
        if latest_path.exists():
            shutil.copy2(latest_path, self.versions_dir / f"{name}_{ts}_prev.joblib")
        if latest_meta_path.exists():
            shutil.copy2(latest_meta_path, self.versions_dir / f"{name}_{ts}_prev_meta.json")

        versioned_path = self.versions_dir / f"{name}_{ts}.joblib"
        joblib.dump(estimator, versioned_path)
        joblib.dump(estimator, latest_path)

        meta_out = dict(metadata)
        meta_out["saved_at_utc"] = ts
        meta_out["versioned_path"] = str(versioned_path)
        with latest_meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2, default=str)
        return latest_path

    def load_model(self, name: str) -> tuple[Any, dict[str, Any]]:
        latest_path = self.models_dir / f"{name}.joblib"
        latest_meta_path = self.models_dir / f"{name}_meta.json"
        if not latest_path.exists():
            raise FileNotFoundError(f"Saved model '{name}' not found at {latest_path}")
        model = joblib.load(latest_path)
        meta = {}
        if latest_meta_path.exists():
            with latest_meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
        return model, meta
