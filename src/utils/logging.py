"""Structured logging configuration for FloodLens AI.

Supports JSON logs for production/automated pipelines and human-readable text
logs for interactive development.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Formats Python log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(
    level: str = "INFO",
    log_format: str = "json",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Configure root logger for FloodLens AI.

    Args:
        level: Standard logging level name (e.g., ``"INFO"``, ``"DEBUG"``).
        log_format: ``"json"`` or ``"text"``.
        log_file: Optional path to a rotating/append log file.

    Returns:
        Configured ``"floodlens"`` logger instance.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("floodlens")
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Avoid duplicate handlers if setup_logging is called repeatedly.
    if logger.handlers:
        logger.handlers.clear()

    if log_format.lower() == "json":
        formatter: logging.Formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``floodlens`` namespace."""
    if not name.startswith("floodlens"):
        name = f"floodlens.{name}"
    return logging.getLogger(name)
