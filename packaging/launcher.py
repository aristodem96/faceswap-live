"""Entry point of the packaged FaceSwap Live.app (PyInstaller runs this file, D46)."""

import sys

from faceswap.app import main

if __name__ == "__main__":
    # Finder used to pass a "-psn_0_12345" process id argument; argparse would reject it.
    sys.exit(main([arg for arg in sys.argv[1:] if not arg.startswith("-psn_")]))
