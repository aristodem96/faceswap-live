"""Download ONNX models into models/ with SHA256 verification.

Never runs implicitly: shows what will be downloaded (name, URL, size) and asks for
confirmation unless --yes is given.

Usage:
    uv run python scripts/download_models.py            # all missing models, asks first
    uv run python scripts/download_models.py buffalo_l  # only selected models
    uv run python scripts/download_models.py --list     # show manifest and local status
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
CHUNK = 1 << 20


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    size: int  # bytes of the downloaded file
    sha256: str | None  # None = not pinned yet (trust on first use, then pin it here)
    kind: str  # "zip" (extracted into models/<name>/) or "file" (saved as models/<filename>)
    expected_files: tuple[str, ...]  # relative to models/ — used to detect "already installed"
    license: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


MANIFEST: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            name="buffalo_l",
            url="https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip",
            size=288_621_354,
            # Pinned on first download 2026-12-03 (release asset last-modified 2026-09-03).
            sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
            kind="zip",
            expected_files=("buffalo_l/det_10g.onnx", "buffalo_l/w600k_r50.onnx"),
            license="InsightFace model zoo: non-commercial research use only",
        ),
        ModelSpec(
            name="inswapper_128",
            url="https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx",
            size=554_253_681,
            # Pinned on first download 2026-12-03 (release asset last-modified 2026-09-03).
            sha256="e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af",
            kind="file",
            expected_files=("inswapper_128.onnx",),
            license="InsightFace inswapper: non-commercial research use only",
        ),
    ]
}


def is_installed(spec: ModelSpec) -> bool:
    return all((MODELS_DIR / f).is_file() for f in spec.expected_files)


def human(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def download(spec: ModelSpec, dest: Path) -> str:
    """Stream to `dest`, print progress, return SHA256 hex."""
    sha = hashlib.sha256()
    request = urllib.request.Request(spec.url, headers={"User-Agent": "faceswap-live-downloader"})
    with urllib.request.urlopen(request, timeout=60) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or spec.size)
        done = 0
        last_pct = -1
        while chunk := resp.read(CHUNK):
            out.write(chunk)
            sha.update(chunk)
            done += len(chunk)
            pct = done * 100 // total if total else 0
            if pct != last_pct and pct % 5 == 0:
                print(f"  {spec.filename}: {pct:3d}%  ({human(done)} / {human(total)})", flush=True)
                last_pct = pct
    if done != spec.size:
        raise RuntimeError(f"size mismatch: got {done} bytes, expected {spec.size}")
    return sha.hexdigest()


def safe_extract(archive: Path, target: Path) -> list[str]:
    """Extract a zip refusing absolute paths / '..' (zip-slip). Returns member names."""
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        for name in names:
            p = Path(name)
            if p.is_absolute() or ".." in p.parts:
                raise RuntimeError(f"unsafe path in archive: {name}")
        zf.extractall(target)
    return names


def install(spec: ModelSpec) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS_DIR, prefix=".download-") as tmp:
        tmp_dir = Path(tmp)
        archive = tmp_dir / spec.filename
        print(f"Downloading {spec.name} from {spec.url}")
        digest = download(spec, archive)
        print(f"  sha256 = {digest}")
        if spec.sha256 is None:
            print("  WARNING: no pinned SHA256 in the manifest yet; pin the value above.")
        elif digest != spec.sha256:
            raise RuntimeError(f"SHA256 mismatch for {spec.name}: {digest} != {spec.sha256}")

        if spec.kind == "file":
            shutil.move(archive, MODELS_DIR / spec.filename)
            return

        extract_dir = tmp_dir / "extract"
        names = safe_extract(archive, extract_dir)
        # Archives either contain files at the root or inside a single "<name>/" folder.
        source = extract_dir / spec.name if (extract_dir / spec.name).is_dir() else extract_dir
        target = MODELS_DIR / spec.name
        if target.exists():
            raise RuntimeError(f"{target} exists but is incomplete; move it away and retry")
        shutil.move(source, target)
        print(f"  extracted {len(names)} files into {target.relative_to(PROJECT_DIR)}/")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "models", nargs="*", help=f"models to fetch (default: all): {', '.join(MANIFEST)}"
    )
    parser.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    parser.add_argument("--list", action="store_true", help="show manifest and local status")
    args = parser.parse_args()

    unknown = [m for m in args.models if m not in MANIFEST]
    if unknown:
        parser.error(f"unknown model(s): {', '.join(unknown)}")
    selected = [MANIFEST[m] for m in (args.models or MANIFEST)]

    if args.list:
        for spec in MANIFEST.values():
            state = "installed" if is_installed(spec) else "missing"
            print(f"{spec.name:<12} {state:<10} {human(spec.size):>9}  {spec.url}")
            print(f"{'':<12} {spec.license}")
        return 0

    todo = [s for s in selected if not is_installed(s)]
    if not todo:
        print("All selected models are already installed.")
        return 0

    print("Will download:")
    for spec in todo:
        print(f"  - {spec.name}: {human(spec.size)} from {spec.url}\n    license: {spec.license}")
    print(f"  total: {human(sum(s.size for s in todo))} into {MODELS_DIR}")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Aborted.")
        return 1

    for spec in todo:
        try:
            install(spec)
        except Exception as exc:
            print(f"FAILED {spec.name}: {exc}", file=sys.stderr)
            return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
