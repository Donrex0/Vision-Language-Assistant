"""Device utilities."""

from __future__ import annotations

from typing import Any

import torch


def choose_device(requested: str = "auto") -> str:
    requested = (requested or "auto").lower()
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            print("CUDA was requested but is not available. Falling back to CPU.")
            return "cpu"
        if requested == "mps":
            mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            if not mps_available:
                print("MPS was requested but is not available. Falling back to CPU.")
                return "cpu"
        return requested

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def move_batch_to_device(batch: dict[str, Any], device: str) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def model_dtype_for_device(device: str):
    """Use float16 on CUDA for speed, float32 elsewhere for compatibility."""
    if device == "cuda":
        return torch.float16
    return torch.float32
