"""
Device detection and memory query utilities.
"""

from __future__ import annotations

import torch


def get_device(device_str: str | None = None) -> torch.device:
    """
    Return torch.device (CUDA if available or user specified).
    """
    if device_str is not None:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_gpu_memory_info(device_index: int = 0) -> tuple[float, float, float]:
    """
    Return allocated, reserved, and total memory in GB for the given CUDA device.
    """
    if not torch.cuda.is_available():
        return 0.0, 0.0, 0.0

    allocated = torch.cuda.memory_allocated(device_index) / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(device_index) / (1024 ** 3)
    total = torch.cuda.get_device_properties(device_index).total_memory / (1024 ** 3)
    return allocated, reserved, total
