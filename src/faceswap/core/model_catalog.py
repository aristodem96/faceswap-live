"""Downloadable models: manifest, SHA256-verified download/install, local FP16 build.

Nothing here runs by itself: the app asks the user first (name, URL, size, license) and only then
calls `install()` (DECISIONS D5, D32); `scripts/download_models.py` is the CLI over the same code.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import ssl
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from faceswap.core.errors import FaceSwapError

logger = logging.getLogger(__name__)

CHUNK = 1 << 20
INSWAPPER_FP32 = "inswapper_128.onnx"
INSWAPPER_FP16 = "inswapper_128_fp16.onnx"

Progress = Callable[[int, int], None]  # (bytes done, bytes total)


class DownloadError(FaceSwapError):
    """Download failed, was corrupted (size / SHA256 mismatch) or could not be installed."""


class DownloadCancelled(FaceSwapError):
    """The user cancelled a download."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    size: int  # bytes of the downloaded file
    sha256: str | None  # None = not pinned yet (trust on first use, then pin it here)
    kind: str  # "zip" (extracted into models/<name>/) or "file" (saved as models/<filename>)
    expected_files: tuple[str, ...]  # relative to models/ — used to detect "already installed"
    license: str
    description: str = ""

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


_FF = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0"
_IF = "https://github.com/deepinsight/insightface/releases/download/model-zoo"

MANIFEST: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            name="buffalo_l",
            url=f"{_IF}/buffalo_l.zip",
            size=288_621_354,
            # Pinned on first download 2026-12-03 (release asset last-modified 2026-09-03).
            sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
            kind="zip",
            expected_files=("buffalo_l/det_10g.onnx", "buffalo_l/w600k_r50.onnx"),
            license="InsightFace model zoo: non-commercial research use only",
            description="Face detection, landmarks and recognition (required)",
        ),
        ModelSpec(
            name="inswapper_128",
            url=f"{_IF}/{INSWAPPER_FP32}",
            size=554_253_681,
            # Pinned on first download 2026-12-03 (release asset last-modified 2026-09-03).
            sha256="e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af",
            kind="file",
            expected_files=(INSWAPPER_FP32,),
            license="InsightFace inswapper: non-commercial research use only",
            description="Face swap model (required); the faster FP16 copy is built locally",
        ),
        # Face enhancers (M7), ONNX exports hosted by FaceFusion. Chosen by the user 2026-12-03.
        ModelSpec(
            name="gpen_bfr_256",
            url=f"{_FF}/gpen_bfr_256.onnx",
            size=75_792_988,
            # Pinned on first download 2026-12-03.
            sha256="bad8bf0426873828df2dbf4e3b3d9ababba9da7965b8b72426569486f7ae5c25",
            kind="file",
            expected_files=("gpen_bfr_256.onnx",),
            license="GPEN (Alibaba): academic / non-commercial use only",
            description="Face enhancer, 256 px (optional)",
        ),
        ModelSpec(
            name="gfpgan_1.4",
            url=f"{_FF}/gfpgan_1.4.onnx",
            size=340_299_087,
            # Pinned on first download 2026-12-03.
            sha256="accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
            kind="file",
            expected_files=("gfpgan_1.4.onnx",),
            license="GFPGAN (Tencent ARC): Apache-2.0; StyleGAN2 parts under the NVIDIA license",
            description="Face enhancer, 512 px (optional)",
        ),
    ]
}


def human_size(n: int) -> str:
    return f"{n / 1e6:.0f} MB" if n >= 10e6 else f"{n / 1e6:.1f} MB"


def is_installed(spec: ModelSpec, models_dir: Path) -> bool:
    return all((models_dir / f).is_file() for f in spec.expected_files)


def missing_required(models_dir: Path) -> list[ModelSpec]:
    """Models the app cannot work without. The swapper counts as present in FP16 or FP32."""
    missing = []
    if not is_installed(MANIFEST["buffalo_l"], models_dir):
        missing.append(MANIFEST["buffalo_l"])
    if not ((models_dir / INSWAPPER_FP16).is_file() or (models_dir / INSWAPPER_FP32).is_file()):
        missing.append(MANIFEST["inswapper_128"])
    return missing


def ssl_context() -> ssl.SSLContext:
    """HTTPS with certifi's CA bundle. The python.org Python (and the packaged .app built from it)
    looks for CA certificates in /Library/Frameworks/Python.framework/…/cert.pem, which exists
    only where that installer ran: on another Mac every download failed with
    CERTIFICATE_VERIFY_FAILED (D46)."""
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def check_downloads(timeout_s: float = 20.0) -> bool:
    """HEAD every model URL with the app's TLS setup; logs one line each. Nothing is downloaded.
    Diagnostic for the packaged app (`FaceSwap Live --check-downloads`)."""
    ok = True
    for spec in MANIFEST.values():
        request = urllib.request.Request(
            spec.url, method="HEAD", headers={"User-Agent": "faceswap-live-downloader"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s, context=ssl_context()) as r:
                logger.info("OK   %s: HTTP %s, %s", spec.name, r.status, human_size(spec.size))
        except OSError as exc:
            ok = False
            logger.error("FAIL %s: %s", spec.name, exc)
    return ok


def download(
    spec: ModelSpec,
    dest: Path,
    progress: Progress | None = None,
    cancel: threading.Event | None = None,
) -> str:
    """Stream `spec.url` to `dest`; returns the SHA256 hex. Raises DownloadCancelled/-Error."""
    sha = hashlib.sha256()
    request = urllib.request.Request(spec.url, headers={"User-Agent": "faceswap-live-downloader"})
    done = 0
    try:
        with (
            urllib.request.urlopen(request, timeout=60, context=ssl_context()) as resp,
            dest.open("wb") as out,
        ):
            total = int(resp.headers.get("Content-Length") or spec.size)
            while chunk := resp.read(CHUNK):
                if cancel is not None and cancel.is_set():
                    raise DownloadCancelled(f"Download of {spec.name} cancelled")
                out.write(chunk)
                sha.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
    except OSError as exc:  # URLError, timeouts, disk errors
        raise DownloadError(f"Cannot download {spec.name}: {exc}") from exc
    if done != spec.size:
        raise DownloadError(f"{spec.name}: got {done} bytes, expected {spec.size}")
    return sha.hexdigest()


def _safe_extract(archive: Path, target: Path) -> list[str]:
    """Extract a zip refusing absolute paths / '..' (zip-slip). Returns member names."""
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        for name in names:
            p = Path(name)
            if p.is_absolute() or ".." in p.parts:
                raise DownloadError(f"unsafe path in archive: {name}")
        zf.extractall(target)
    return names


def install(
    spec: ModelSpec,
    models_dir: Path,
    progress: Progress | None = None,
    cancel: threading.Event | None = None,
) -> str:
    """Download + verify + move into `models_dir` (atomic per model). Returns the SHA256.

    A model without a pinned hash is accepted (trust on first use); the caller logs the hash.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".download-") as tmp:
        tmp_dir = Path(tmp)
        archive = tmp_dir / spec.filename
        digest = download(spec, archive, progress, cancel)
        if spec.sha256 is not None and digest != spec.sha256:
            raise DownloadError(
                f"{spec.name}: SHA256 mismatch (file corrupted or replaced on the server)"
            )
        if spec.kind == "file":
            shutil.move(archive, models_dir / spec.filename)
        else:
            extract_dir = tmp_dir / "extract"
            _safe_extract(archive, extract_dir)
            # Archives contain files at the root or inside a single "<name>/" folder.
            nested = extract_dir / spec.name
            source = nested if nested.is_dir() else extract_dir
            target = models_dir / spec.name
            if target.exists():
                raise DownloadError(f"{target} exists but is incomplete; move it away and retry")
            shutil.move(source, target)
    if spec.name == "inswapper_128":
        build_inswapper_fp16(models_dir)
    return digest


def build_inswapper_fp16(models_dir: Path, *, force: bool = False) -> Path | None:
    """Local FP16 copy of inswapper (faster on CoreML GPU, DECISIONS D20). No download."""
    src, dst = models_dir / INSWAPPER_FP32, models_dir / INSWAPPER_FP16
    if not src.is_file() or (dst.exists() and not force):
        return None
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model16 = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    tmp = dst.with_suffix(".onnx.tmp")
    onnx.save(model16, str(tmp))
    tmp.replace(dst)
    return dst


def install_all(
    specs: Iterable[ModelSpec],
    models_dir: Path,
    progress: Callable[[ModelSpec, int, int], None] | None = None,
    cancel: threading.Event | None = None,
) -> None:
    """Install in order; stops at the first failure (already installed ones stay)."""
    for spec in specs:
        if not is_installed(spec, models_dir):
            install(spec, models_dir, _throttled(spec, progress), cancel)


def _throttled(
    spec: ModelSpec, progress: Callable[[ModelSpec, int, int], None] | None
) -> Progress | None:
    """Per-model progress callback, at most ~10 calls/s (keeps the UI event queue small)."""
    if progress is None:
        return None
    last = 0.0

    def report(done: int, total: int) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last > 0.1 or done >= total:
            last = now
            progress(spec, done, total)

    return report
