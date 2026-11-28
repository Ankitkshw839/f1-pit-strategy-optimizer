"""Configuration loader for YAML project and experiment settings."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_all_configs(config_dir: str | Path = CONFIG_DIR) -> dict[str, dict[str, Any]]:
    """Load all standard project YAML configurations with portable path resolution."""
    cdir = Path(config_dir)
    res = {
        "project": load_yaml(cdir / "project.yaml"),
        "data_sources": load_yaml(cdir / "data_sources.yaml"),
        "qatar_2026": load_yaml(cdir / "qatar_2026.yaml"),
        "model": load_yaml(cdir / "model_config.yaml"),
        "simulation": load_yaml(cdir / "simulation.yaml"),
    }
    if "paths" in res["project"]:
        for k, v in res["project"]["paths"].items():
            p = Path(v)
            if not p.is_absolute():
                res["project"]["paths"][k] = str((PROJECT_ROOT / p).resolve())
    return res


def ensure_project_dirs(project_cfg: dict[str, Any] | None = None) -> None:
    """Ensure all configured data and artifact directories exist on disk."""
    cfg = project_cfg or load_yaml(CONFIG_DIR / "project.yaml")
    for path_str in cfg.get("paths", {}).values():
        p = Path(path_str)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
