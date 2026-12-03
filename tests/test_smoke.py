from __future__ import annotations

import subprocess
import sys

import faceswap


def test_version() -> None:
    assert faceswap.__version__ == "0.1.0"


def test_module_entry_point_runs() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "faceswap"], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    assert "FaceSwap Live 0.1.0" in proc.stderr  # logging goes to stderr
