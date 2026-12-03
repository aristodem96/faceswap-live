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
HYPERSWAP = "hyperswap_1a_256.onnx"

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
    # For the download chooser (D49): a readable name, and what it is good for / costs.
    title: str = ""
    advice: str = ""
    recommended: bool = False

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


_FF = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0"
_IF = "https://github.com/deepinsight/insightface/releases/download/model-zoo"
_FF_ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download"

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
            title="Face detector (insightface buffalo_l)",
            advice="Always needed: finds faces, their landmarks and the identity of the "
            "photo face.",
            recommended=True,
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
            description="Face swap model, 128 px (optional); the faster FP16 copy is built locally",
            title="inswapper 128",
            advice="Older 128 px swap model: softer picture, a bit slower than HyperSwap. "
            "Only if HyperSwap does not suit your face.",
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
            title="GPEN 256 enhancer",
            advice="Sharper eyes, teeth and skin after the swap, about 40% fewer FPS. Fine "
            "on M Pro / Max; with HyperSwap usually not needed.",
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
            title="GFPGAN 1.4 enhancer",
            advice="Strongest enhancer but very slow (~5 fps on an M3 Pro): for recordings, "
            "not for calls.",
        ),
        # M13 (D48), chosen by the user 2026-12-03: sharper swap model and two mask models.
        ModelSpec(
            name="hyperswap_1a_256",
            url=f"{_FF_ASSETS}/models-3.3.0/hyperswap_1a_256.onnx",
            size=402_742_682,
            # Pinned on first download 2026-12-03; CRC32 matched FaceFusion's .hash file.
            sha256="c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
            kind="file",
            expected_files=("hyperswap_1a_256.onnx",),
            license="FaceFusion HyperSwap: ResearchRAIL (non-commercial research use only)",
            description="Face swap model, 256 px: sharper than inswapper (optional)",
            title="HyperSwap 1a (swap model)",
            advice="Best choice: the sharpest picture (256 px) and the fastest swap. The default.",
            recommended=True,
        ),
        ModelSpec(
            name="hyperswap_1b_256",
            url=f"{_FF_ASSETS}/models-3.3.0/hyperswap_1b_256.onnx",
            size=402_742_682,
            # Pinned on first download 2026-12-03; CRC32 36312901 matched FaceFusion's .hash.
            sha256="5124031789c42f71b9558fb71954ef7aedb6da7ed9fac79293e23c61a792a73e",
            kind="file",
            expected_files=("hyperswap_1b_256.onnx",),
            license="FaceFusion HyperSwap: ResearchRAIL (non-commercial research use only)",
            description="Face swap model, 256 px: HyperSwap 1a's architecture, other training "
            "(optional)",
            title="HyperSwap 1b (swap model)",
            advice="Same model as 1a with other training: your face can look a bit "
            "different. Only to compare with 1a.",
        ),
        ModelSpec(
            name="hyperswap_1c_256",
            url=f"{_FF_ASSETS}/models-3.3.0/hyperswap_1c_256.onnx",
            size=402_742_682,
            # Pinned on first download 2026-12-03; CRC32 83c5ce36 matched FaceFusion's .hash.
            sha256="5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5",
            kind="file",
            expected_files=("hyperswap_1c_256.onnx",),
            license="FaceFusion HyperSwap: ResearchRAIL (non-commercial research use only)",
            description="Face swap model, 256 px: HyperSwap 1a's architecture, other training "
            "(optional)",
            title="HyperSwap 1c (swap model)",
            advice="Same model as 1a with other training: your face can look a bit "
            "different. Only to compare with 1a and 1b.",
        ),
        ModelSpec(
            name="xseg_1",
            url=f"{_FF_ASSETS}/models-3.1.0/xseg_1.onnx",
            size=70_324_286,
            # Pinned on first download 2026-12-03; CRC32 matched FaceFusion's .hash file.
            sha256="c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3",
            kind="file",
            expected_files=("xseg_1.onnx",),
            license="XSeg (DeepFaceLab, FaceFusion export): GPL-3.0",
            description="Occlusion mask: hands and objects stay in front of the face (optional)",
            title="Hands in front (occlusion mask)",
            advice="A hand, cup or microphone in front of your face stays visible. Almost "
            "free (runs on the GPU next to the swap).",
            recommended=True,
        ),
        ModelSpec(
            name="bisenet_resnet_18",
            url=f"{_FF_ASSETS}/models-3.1.0/bisenet_resnet_18.onnx",
            size=53_205_356,
            # Pinned on first download 2026-12-03; CRC32 matched FaceFusion's .hash file.
            sha256="2218b6183c26ca5c83303232d682a536c670c13ea9695f716c777d1f244eefe9",
            kind="file",
            expected_files=("bisenet_resnet_18.onnx",),
            license="BiSeNet face parsing (FaceFusion export): MIT",
            description="Face parsing mask: follows the real face outline (optional)",
            title="Face shape (AI mask)",
            advice="The swap follows your real face outline: hair over the forehead, ears "
            "and beard edge stay yours. About 1-3 fps less.",
        ),
    ]
}


def human_size(n: int) -> str:
    return f"{n / 1e6:.0f} MB" if n >= 10e6 else f"{n / 1e6:.1f} MB"


def is_installed(spec: ModelSpec, models_dir: Path) -> bool:
    return all((models_dir / f).is_file() for f in spec.expected_files)


REQUIRED_SPEC = "buffalo_l"  # detection, landmarks, recognition
# Downloads that give a swap model (installing inswapper_128 also builds the FP16 copy).
SWAP_SPECS = ("hyperswap_1a_256", "hyperswap_1b_256", "hyperswap_1c_256", "inswapper_128")
DEFAULT_SWAP_SPEC = "hyperswap_1a_256"
SWAP_FILES = (
    INSWAPPER_FP16,
    INSWAPPER_FP32,
    HYPERSWAP,
    "hyperswap_1b_256.onnx",
    "hyperswap_1c_256.onnx",
)


def has_swap_model(models_dir: Path) -> bool:
    return any((models_dir / f).is_file() for f in SWAP_FILES)


def missing_required(models_dir: Path) -> list[ModelSpec]:
    """Models the app cannot work without: buffalo_l and one swap model (any of inswapper FP16 /
    FP32 / HyperSwap). Without any, the default HyperSwap is offered (D48; smaller than inswapper).
    """
    missing = []
    if not is_installed(MANIFEST[REQUIRED_SPEC], models_dir):
        missing.append(MANIFEST[REQUIRED_SPEC])
    if not has_swap_model(models_dir):
        missing.append(MANIFEST[DEFAULT_SWAP_SPEC])
    return missing


@dataclass(frozen=True, slots=True)
class DownloadChoice:
    """One not-yet-installed model in the download chooser (ui.download_dialog)."""

    spec: ModelSpec
    group: str  # "required" | "swap" | "optional"
    checked: bool  # pre-selected
    locked: bool  # can't be unticked (the app needs it)


def download_choices(models_dir: Path) -> list[DownloadChoice]:
    """Every model that is not installed, grouped; pre-selected = what the app needs to run
    (buffalo_l, and HyperSwap 1a when there is no swap model). Optional extras start unticked."""
    need_swap = not has_swap_model(models_dir)
    choices = []
    for spec in MANIFEST.values():
        if is_installed(spec, models_dir):
            continue
        if spec.name == REQUIRED_SPEC:
            choices.append(DownloadChoice(spec, "required", True, True))
        elif spec.name in SWAP_SPECS:
            checked = need_swap and spec.name == DEFAULT_SWAP_SPEC
            choices.append(DownloadChoice(spec, "swap", checked, False))
        else:
            choices.append(DownloadChoice(spec, "optional", False, False))
    order = {"required": 0, "swap": 1, "optional": 2}

    def rank(c: DownloadChoice) -> tuple[int, int]:  # swap models: best first
        return order[c.group], SWAP_SPECS.index(c.spec.name) if c.group == "swap" else 0

    return sorted(choices, key=rank)


def selection_problem(models_dir: Path, selected: Iterable[str]) -> str:
    """Why the app would not work with this selection ("" = fine)."""
    names = set(selected)
    if not is_installed(MANIFEST[REQUIRED_SPEC], models_dir) and REQUIRED_SPEC not in names:
        return "buffalo_l is needed to find faces."
    if not has_swap_model(models_dir) and not names & set(SWAP_SPECS):
        return "Pick at least one face swap model."
    return ""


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
