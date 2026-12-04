"""User-visible file locations that don't belong to one module."""

from __future__ import annotations

from pathlib import Path


def log_dir() -> Path:
    """Where the packaged app writes its log (D46); the usual macOS place."""
    return Path.home() / "Library" / "Logs" / "FaceSwap Live"


def log_file_path() -> Path:
    return log_dir() / "faceswap.log"


def cache_dir() -> Path:
    """Re-creatable files (compiled CoreML models); the usual macOS place."""
    return Path.home() / "Library" / "Caches" / "FaceSwap Live"
