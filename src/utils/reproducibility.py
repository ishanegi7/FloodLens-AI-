"""Reproducibility helpers for seeds, device selection, and runtime metadata."""

from __future__ import annotations

import os
import platform
import random
import sys
from typing import Any

import numpy as np


def set_global_seed(seed: int = 42, deterministic_torch: bool = True) -> dict[str, Any]:
    """Set random seeds across Python, NumPy, and PyTorch (if installed).

    Args:
        seed: Non-negative integer seed value.
        deterministic_torch: When True, requests deterministic CuDNN/PyTorch
            behavior where supported.

    Returns:
        Dictionary recording the applied seed and libraries seeded.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    seeded = ["python", "numpy"]
    torch_deterministic = False

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch_deterministic = True
        seeded.append("torch")
    except ImportError:
        pass

    return {
        "seed": seed,
        "seeded_libraries": seeded,
        "torch_deterministic": torch_deterministic,
    }


def select_device(requested: str = "auto") -> str:
    """Select computation device with automatic CPU fallback.

    Args:
        requested: ``"auto"``, ``"cpu"``, or ``"cuda"``.

    Returns:
        Selected device string (``"cuda"`` or ``"cpu"``).
    """
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Invalid device request '{requested}'. Choose auto/cpu/cuda.")

    if requested == "cpu":
        return "cpu"

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass

    return "cpu"


def get_runtime_metadata() -> dict[str, Any]:
    """Capture non-sensitive environment metadata for experiment logs."""
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy_version": np.__version__,
        "cuda_available": False,
        "torch_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return info
