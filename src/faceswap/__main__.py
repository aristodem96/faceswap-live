"""Allows `python -m faceswap`."""

from __future__ import annotations

import sys

from faceswap.app import main

if __name__ == "__main__":
    sys.exit(main())
