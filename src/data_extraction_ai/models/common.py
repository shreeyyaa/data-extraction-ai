"""Shared helpers for loading local Hugging Face checkpoints."""

from pathlib import Path


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def require_local_dir(path: Path) -> Path:
    """Checkpoints must exist locally; we never download from the Hub implicitly."""
    if not path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {path}")
    return path
