"""Unit tests for FloodLens AI configuration loading."""

from __future__ import annotations

import pytest

from src.utils.config import get_study_region, load_all_configs, load_yaml_config


def test_load_all_configs_contains_expected_sections() -> None:
    configs = load_all_configs()
    assert set(configs.keys()) == {"app", "data", "training", "models"}
    assert configs["app"]["app"]["name"] == "FloodLens AI"
    assert configs["data"]["grid"]["target_resolution_m"] == 500
    assert configs["training"]["training"]["splits"]["forbid_random_pixel_split"] is True
    assert "unet" in configs["models"]["models"]


def test_get_study_region_returns_valid_bbox() -> None:
    region = get_study_region("assam_guwahati_pilot")
    min_lon, min_lat, max_lon, max_lat = region["bbox"]
    assert -180.0 <= min_lon < max_lon <= 180.0
    assert -90.0 <= min_lat < max_lat <= 90.0
    assert len(region["candidate_events"]) >= 2


def test_get_study_region_unknown_raises_key_error() -> None:
    with pytest.raises(KeyError, match="Unknown study region"):
        get_study_region("nonexistent_region")


def test_load_yaml_config_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_config("configs/does_not_exist.yaml")
