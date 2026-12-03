"""Registry of face-swap models selectable in the UI (DECISIONS D24).

Each entry knows its files and how to build its `Swapper` adapter. A model runs only when its
file is in the models dir; entries with a `download` (core.model_catalog.MANIFEST key) are listed
in the UI anyway and downloaded after the user confirms (file, source, size, license). Adding a
model = writing an adapter (see `core.swapper.InswapperSwapper`) + one entry below + its
download entry in core.model_catalog.MANIFEST (SHA256-pinned).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from faceswap.core.models import LazyModel
from faceswap.core.swapper import (
    COREML_OPTIONS,
    HYPERSWAP_FILE,
    INSWAPPER_FILE,
    INSWAPPER_FP16_FILE,
    HyperSwapSwapper,
    InswapperSwapper,
    Provider,
    Swapper,
)
from faceswap.core.system_info import ANY_APPLE_SILICON, TIER_BASE, Requirement

logger = logging.getLogger(__name__)

SwapperFactory = Callable[[Path, list[Provider]], Swapper]


@dataclass(frozen=True, slots=True)
class SwapModelInfo:
    id: str
    label: str
    file: str  # relative to the models dir
    description: str
    license: str
    factory: SwapperFactory
    requirement: Requirement = ANY_APPLE_SILICON
    download: str = ""  # MANIFEST key: offered for download when the file is missing
    # M3 Pro calibration for the speed hints (core.perf_probe, D45/D48): median generate() ms on
    # the GPU and the Neural Engine, and the rest of the per-frame GPU path (align, paste-back,
    # its size grows with the crop) from scripts/benchmark.py: 1000 / fps - gpu.
    ref_gpu_ms: float = 54.0
    ref_ane_ms: float = 120.0
    ref_extra_ms: float = 4.3

    def is_available(self, models_dir: Path) -> bool:
        return (models_dir / self.file).is_file()


SWAP_MODELS: tuple[SwapModelInfo, ...] = (
    SwapModelInfo(
        id="hyperswap_1a_256",
        label="HyperSwap 256 (1a)",
        file=HYPERSWAP_FILE,
        description="FaceFusion HyperSwap 1a: 256 px output (2x inswapper), sharper eyes, teeth "
        "and skin. ~41 ms/face on the GPU of an M3 Pro (faster than inswapper).",
        license="ResearchRAIL: non-commercial research use only (FaceFusion)",
        factory=lambda path, providers: HyperSwapSwapper(path, providers=providers),
        requirement=Requirement(TIER_BASE, 8, "M1+ · 8 GB · 256 px, sharper"),
        download="hyperswap_1a_256",
        ref_gpu_ms=40.7,
        ref_ane_ms=60.8,
        ref_extra_ms=12.5,
    ),
    SwapModelInfo(
        id="hyperswap_1b_256",
        label="HyperSwap 256 (1b)",
        file="hyperswap_1b_256.onnx",
        description="FaceFusion HyperSwap 1b: same architecture and speed as 1a (the default), "
        "other training, so the same face can look different. FaceFusion publishes no ranking: "
        "compare live.",
        license="ResearchRAIL: non-commercial research use only (FaceFusion)",
        factory=lambda path, providers: HyperSwapSwapper(path, providers=providers),
        requirement=Requirement(TIER_BASE, 8, "M1+ · 8 GB · 256 px, sharper"),
        download="hyperswap_1b_256",
        ref_gpu_ms=40.7,
        ref_ane_ms=60.8,
        ref_extra_ms=12.5,
    ),
    SwapModelInfo(
        id="hyperswap_1c_256",
        label="HyperSwap 256 (1c)",
        file="hyperswap_1c_256.onnx",
        description="FaceFusion HyperSwap 1c: same architecture and speed as 1a (the default), "
        "other training, so the same face can look different. FaceFusion publishes no ranking: "
        "compare live.",
        license="ResearchRAIL: non-commercial research use only (FaceFusion)",
        factory=lambda path, providers: HyperSwapSwapper(path, providers=providers),
        requirement=Requirement(TIER_BASE, 8, "M1+ · 8 GB · 256 px, sharper"),
        download="hyperswap_1c_256",
        ref_gpu_ms=40.7,
        ref_ane_ms=60.8,
        ref_extra_ms=12.5,
    ),
    SwapModelInfo(
        id="inswapper_128_fp16",
        label="inswapper 128 (FP16)",
        file=INSWAPPER_FP16_FILE,
        description="insightface inswapper, FP16 (built locally from the FP32 download). "
        "128 px; ~56 ms/face on GPU, same quality as FP32.",
        license="non-commercial research only (insightface)",
        factory=lambda path, providers: InswapperSwapper(path, providers=providers),
        download="inswapper_128",  # installing it also builds this FP16 copy
    ),
    SwapModelInfo(
        id="inswapper_128",
        label="inswapper 128 (FP32)",
        file=INSWAPPER_FILE,
        description="insightface inswapper, original FP32 weights. ~66 ms/face on GPU.",
        license="non-commercial research only (insightface)",
        factory=lambda path, providers: InswapperSwapper(path, providers=providers),
        requirement=Requirement(TIER_BASE, 8, "M1+ · 8 GB · slower than FP16"),
        ref_gpu_ms=66.0,
        ref_ane_ms=298.0,
    ),
)
# HyperSwap: sharper and faster than inswapper (D48); the first-start download on a new Mac.
DEFAULT_SWAP_MODEL = SWAP_MODELS[0].id


def available_swap_models(models_dir: Path) -> list[SwapModelInfo]:
    return [info for info in SWAP_MODELS if info.is_available(models_dir)]


def offered_swap_models(models_dir: Path) -> list[SwapModelInfo]:
    """What the model menu lists: models present + the downloadable ones that are missing."""
    return [info for info in SWAP_MODELS if info.is_available(models_dir) or info.download]


def find_swap_model(model_id: str) -> SwapModelInfo | None:
    return next((info for info in SWAP_MODELS if info.id == model_id), None)


def resolve_swap_model(model_id: str, models_dir: Path) -> SwapModelInfo:
    """The requested model if its files exist, else the first available one (logged), else the
    requested/default entry (loading it then raises ModelNotFoundError with a download hint)."""
    wanted = find_swap_model(model_id) or find_swap_model(DEFAULT_SWAP_MODEL)
    assert wanted is not None
    if wanted.is_available(models_dir):
        return wanted
    available = available_swap_models(models_dir)
    if available:
        logger.warning("Swap model %s not found, using %s", wanted.file, available[0].label)
        return available[0]
    return wanted


def lazy_face_swapper(
    models_dir: Path, *, model_id: str = DEFAULT_SWAP_MODEL, compute_units: str = "CPUAndGPU"
) -> LazyModel[Swapper]:
    """A swapper loading in the background. `compute_units` (CoreML MLComputeUnits):
    "CPUAndGPU" (inswapper FP16 56 ms) or "CPUAndNeuralEngine" (120 ms; an extra worker running in
    parallel with the GPU one, D25)."""
    info = resolve_swap_model(model_id, models_dir)
    providers: list[Provider] = [
        ("CoreMLExecutionProvider", {**COREML_OPTIONS, "MLComputeUnits": compute_units}),
        "CPUExecutionProvider",
    ]

    def load() -> Swapper:
        return info.factory(models_dir / info.file, providers)

    suffix = "" if compute_units == "CPUAndGPU" else " (Neural Engine)"
    return LazyModel(f"face swapper{suffix}", load)
