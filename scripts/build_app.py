"""Build dist/FaceSwap Live.app and a .dmg to copy to another Mac (DECISIONS D46).

    uv run python scripts/build_app.py [--no-dmg]

Models are NOT bundled: on first start the app offers to download them (with confirmation) into
~/Library/Application Support/FaceSwapLive/models. Apple Silicon, macOS 13+; the app is ad-hoc
signed, so the first open needs right-click → Open (see README).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DIST = ROOT / "dist"
APP = DIST / "FaceSwap Live.app"


def run(cmd: list[str], **kwargs: object) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)  # type: ignore[call-overload]


def size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1e6
    return (
        sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink()) / 1e6
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--no-dmg", action="store_true", help="only build the .app")
    args = parser.parse_args()

    from faceswap import __version__

    icon = BUILD / "icon.icns"
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    run([sys.executable, str(ROOT / "packaging" / "make_icon.py"), str(icon)], env=env)
    run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
         "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller"),
         str(ROOT / "packaging" / "faceswap.spec")],
        env={**os.environ, "FACESWAP_ICON": str(icon)},
    )  # fmt: skip
    run(["codesign", "--verify", "--deep", "--strict", str(APP)])
    print(f"App: {APP} ({size_mb(APP):.0f} MB)")

    if not args.no_dmg:
        staging = BUILD / "dmg"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        run(["ditto", str(APP), str(staging / APP.name)])  # keeps symlinks and signatures
        (staging / "Applications").symlink_to("/Applications")
        dmg = DIST / f"FaceSwap-Live-{__version__}.dmg"
        run(["hdiutil", "create", "-volname", "FaceSwap Live", "-srcfolder", str(staging),
             "-ov", "-format", "UDZO", str(dmg)])  # fmt: skip
        shutil.rmtree(staging)
        print(f"Disk image: {dmg} ({size_mb(dmg):.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
