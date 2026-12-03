from __future__ import annotations

import subprocess
import sys

import faceswap


def test_version() -> None:
    assert faceswap.__version__ == "0.1.0"


def test_module_entry_point_version_flag() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "faceswap", "--version"], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    assert "FaceSwap Live 0.1.0" in proc.stdout


def test_core_does_not_import_qt() -> None:
    code = (
        "import sys, faceswap.core.session, faceswap.core.cameras; "
        "sys.exit(any(m.startswith('PySide6') for m in sys.modules))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, "faceswap.core must not import PySide6"
