"""Allows `python -m faceswap`."""

from __future__ import annotations

import multiprocessing
import sys

from faceswap.app import main

if __name__ == "__main__":
    # Voices are converted in a spawned process (D57); the frozen .app needs this to run it.
    multiprocessing.freeze_support()
    sys.exit(main())
