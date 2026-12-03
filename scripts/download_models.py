"""Download ONNX models into models/ with SHA256 verification (CLI over core.model_catalog).

Never runs implicitly: shows what will be downloaded (name, URL, size, license) and asks for
confirmation unless --yes is given. The app offers the same download in a dialog (D32).

Usage:
    uv run python scripts/download_models.py            # missing ★ recommended models, asks first
    uv run python scripts/download_models.py buffalo_l  # only selected models
    uv run python scripts/download_models.py all        # every missing model
    uv run python scripts/download_models.py --list     # all models, advice and local status
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from faceswap.core.errors import FaceSwapError
from faceswap.core.model_catalog import MANIFEST, ModelSpec, human_size, install, is_installed
from faceswap.core.models import default_models_dir

MODELS_DIR = default_models_dir()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "models",
        nargs="*",
        help=f"models to fetch (default: the ★ recommended ones; 'all'): {', '.join(MANIFEST)}",
    )
    parser.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    parser.add_argument("--list", action="store_true", help="show manifest and local status")
    args = parser.parse_args()

    unknown = [m for m in args.models if m not in MANIFEST and m != "all"]
    if unknown:
        parser.error(f"unknown model(s): {', '.join(unknown)}")
    if "all" in args.models:
        selected = list(MANIFEST.values())
    elif args.models:
        selected = [MANIFEST[m] for m in args.models]
    else:
        selected = [s for s in MANIFEST.values() if s.recommended]

    if args.list:
        for spec in MANIFEST.values():
            state = "installed" if is_installed(spec, MODELS_DIR) else "missing"
            star = "★" if spec.recommended else " "
            print(f"{star} {spec.name:<18} {state:<10} {human_size(spec.size):>8}  {spec.title}")
            print(f"  {'':<18} {spec.advice}")
            print(f"  {'':<18} {spec.license}; {spec.url}")
        return 0

    todo = [s for s in selected if not is_installed(s, MODELS_DIR)]
    if not todo:
        print("All selected models are already installed.")
        return 0

    print("Will download:")
    for spec in todo:
        print(f"  - {spec.name}: {human_size(spec.size)} from {spec.url}")
        print(f"    license: {spec.license}")
    print(f"  total: {human_size(sum(s.size for s in todo))} into {MODELS_DIR}")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Aborted.")
        return 1

    for spec in todo:
        try:
            print(f"Downloading {spec.name} from {spec.url}")
            digest = install(spec, MODELS_DIR, _printer(spec))
        except FaceSwapError as exc:
            print(f"FAILED {spec.name}: {exc}", file=sys.stderr)
            return 1
        print(f"  sha256 = {digest}")
        if spec.sha256 is None:
            print("  WARNING: no pinned SHA256 in the manifest yet; pin the value above.")
    print("Done.")
    return 0


def _printer(spec: ModelSpec) -> Callable[[int, int], None]:
    last = -1

    def report(done: int, total: int) -> None:
        nonlocal last
        pct = done * 100 // total if total else 0
        if pct != last and pct % 5 == 0:
            print(f"  {spec.filename}: {pct:3d}%  ({human_size(done)} / {human_size(total)})")
            last = pct

    return report


if __name__ == "__main__":
    sys.exit(main())
