"""Create models/inswapper_128_fp16.onnx from the downloaded FP32 model (local, no download).

FP16 on CoreML GPU: 56 ms vs 66 ms per face, identical identity score and ≤1/255 pixel
difference on sample faces (DECISIONS D20). Inputs/outputs stay FP32, so code is unchanged.

Usage: uv run python scripts/convert_fp16.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC = PROJECT_DIR / "models" / "inswapper_128.onnx"
DST = PROJECT_DIR / "models" / "inswapper_128_fp16.onnx"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing FP16 model")
    args = parser.parse_args()

    if not SRC.is_file():
        print(f"{SRC} not found. Run: uv run python scripts/download_models.py", file=sys.stderr)
        return 1
    if DST.exists() and not args.force:
        print(f"{DST.name} already exists (use --force to rebuild).")
        return 0

    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    t0 = time.perf_counter()
    model = onnx.load(str(SRC))
    model16 = convert_float_to_float16(model, keep_io_types=True)
    tmp = DST.with_suffix(".onnx.tmp")
    onnx.save(model16, str(tmp))
    tmp.replace(DST)
    digest = hashlib.sha256(DST.read_bytes()).hexdigest()
    print(
        f"Wrote {DST.relative_to(PROJECT_DIR)} ({DST.stat().st_size / 1e6:.0f} MB) in "
        f"{time.perf_counter() - t0:.1f}s, sha256={digest}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
