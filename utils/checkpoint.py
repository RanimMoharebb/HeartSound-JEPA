"""
Model checkpoint saving, loading, and inspection utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import torch


def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_path: str | Path,
) -> Path:
    """
    Save model and training state dict to file.
    """
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> Dict[str, Any]:
    """
    Load saved checkpoint dictionary.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    return torch.load(str(path), map_location=device)
