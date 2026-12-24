"""Unit tests for reproducibility helpers and structured logging."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from src.utils.logging import JsonLogFormatter, setup_logging
from src.utils.reproducibility import get_runtime_metadata, select_device, set_global_seed


def test_set_global_seed_produces_repeatable_numpy_draws() -> None:
    info = set_global_seed(123)
    assert info["seed"] == 123
    assert "numpy" in info["seeded_libraries"]
    first = np.random.rand(5)

    set_global_seed(123)
    second = np.random.rand(5)
    np.testing.assert_array_equal(first, second)


def test_set_global_seed_negative_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        set_global_seed(-1)


def test_select_device_cpu_explicit_and_invalid() -> None:
    assert select_device("cpu") == "cpu"
    assert select_device("auto") in {"cpu", "cuda"}
    with pytest.raises(ValueError, match="Invalid device"):
        select_device("tpu")


def test_runtime_metadata_and_json_logger() -> None:
    meta = get_runtime_metadata()
    assert meta["python_version"]
    assert meta["numpy_version"]

    logger = setup_logging(level="INFO", log_format="json")
    assert logger.name == "floodlens"
    record = logging.LogRecord(
        name="floodlens.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello structured log",
        args=(),
        exc_info=None,
    )
    parsed = json.loads(JsonLogFormatter().format(record))
    assert parsed["message"] == "hello structured log"
    assert parsed["level"] == "INFO"
