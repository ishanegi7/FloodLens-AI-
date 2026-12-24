"""Configuration loading utilities for FloodLens AI.

Loads YAML configuration files from ``configs/`` with optional environment
variable overrides via ``.env``. Keeps configuration immutable-friendly and
avoids scattered hardcoded paths or magic numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Resolve repository root relative to this module (src/utils/config.py -> repo root).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a single YAML configuration file.

    Args:
        path: Path to the YAML file. Relative paths are resolved against
            ``PROJECT_ROOT``.

    Returns:
        Parsed dictionary contents of the YAML file.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML root is not a mapping.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved

    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping at root of {resolved}, got {type(data).__name__}")

    return data


def load_all_configs(configs_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load standard FloodLens AI configuration files and environment variables.

    Args:
        configs_dir: Optional override directory containing ``app.yaml``,
            ``data.yaml``, ``training.yaml``, and ``models.yaml``.

    Returns:
        Dictionary keyed by config name (``"app"``, ``"data"``, ``"training"``,
        ``"models"``).
    """
    load_dotenv(PROJECT_ROOT / ".env")
    target_dir = configs_dir or CONFIGS_DIR
    names = ("app", "data", "training", "models")
    return {name: load_yaml_config(target_dir / f"{name}.yaml") for name in names}


def get_study_region(region_id: str, data_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Retrieve a configured study region definition by its identifier.

    Args:
        region_id: Region key defined under ``study_regions`` in ``configs/data.yaml``.
        data_config: Pre-loaded data configuration dictionary. If omitted,
            ``configs/data.yaml`` is loaded from disk.

    Returns:
        Region configuration mapping including ``bbox``, ``crs_utm``, and
        ``candidate_events``.

    Raises:
        KeyError: If ``region_id`` is not defined.
    """
    cfg = data_config if data_config is not None else load_yaml_config(CONFIGS_DIR / "data.yaml")
    regions = cfg.get("study_regions", {})
    if region_id not in regions:
        available = ", ".join(sorted(regions.keys()))
        raise KeyError(f"Unknown study region '{region_id}'. Available: {available}")
    return regions[region_id]


def resolve_project_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the FloodLens AI project root."""
    candidate = Path(relative_or_abs)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
