"""Create models/inswapper_128_fp16.onnx from the downloaded FP32 model (local, no download).

FP16 on CoreML GPU: 56 ms vs 66 ms per face, identical identity score and ≤1/255 pixel
difference on sample faces (DECISIONS D20). Inputs/outputs stay FP32, so code is unchanged.
The app and scripts/download_models.py build it automatically after downloading inswapper.

Usage: uv run python scripts/convert_fp16.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time

from faceswap.core.model_catalog import INSWAPPER_FP16, INSWAPPER_FP32, build_inswapper_fp16
from faceswap.core.models import default_models_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing FP16 model")
    args = parser.parse_args()

    models = default_models_dir()
    if not (models / INSWAPPER_FP32).is_file():
        print(f"{INSWAPPER_FP32} not found. Run: uv run python scripts/download_models.py")
        return 1
    if (models / INSWAPPER_FP16).exists() and not args.force:
        print(f"{INSWAPPER_FP16} already exists (use --force to rebuild).")
        return 0
    t0 = time.perf_counter()
    dst = build_inswapper_fp16(models, force=True)
    assert dst is not None
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"Wrote {dst} ({dst.stat().st_size / 1e6:.0f} MB) in {time.perf_counter() - t0:.1f}s")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
