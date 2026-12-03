"""Registry of face-swap models selectable in the UI (DECISIONS D24).

Each entry knows its files and how to build its `Swapper` adapter. A model is offered only when
its files are present in the models dir — nothing is downloaded from here. Adding a model =
writing an adapter (see `core.swapper.InswapperSwapper`) + one entry below + its download entry
in scripts/download_models.py (with user confirmation, file/URL/size/license first).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from faceswap.core.models import LazyModel
from faceswap.core.swapper import (
    COREML_OPTIONS,
    INSWAPPER_FILE,
    INSWAPPER_FP16_FILE,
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

    def is_available(self, models_dir: Path) -> bool:
        return (models_dir / self.file).is_file()


SWAP_MODELS: tuple[SwapModelInfo, ...] = (
    SwapModelInfo(
        id="inswapper_128_fp16",
        label="inswapper 128 (FP16)",
        file=INSWAPPER_FP16_FILE,
        description="insightface inswapper, FP16 (built by scripts/convert_fp16.py). "
        "~56 ms/face on GPU, same quality as FP32.",
        license="non-commercial research only (insightface)",
        factory=lambda path, providers: InswapperSwapper(path, providers=providers),
    ),
    SwapModelInfo(
        id="inswapper_128",
        label="inswapper 128 (FP32)",
        file=INSWAPPER_FILE,
        description="insightface inswapper, original FP32 weights. ~66 ms/face on GPU.",
        license="non-commercial research only (insightface)",
        factory=lambda path, providers: InswapperSwapper(path, providers=providers),
        requirement=Requirement(TIER_BASE, 8, "M1+ · 8 GB · slower than FP16"),
    ),
)
DEFAULT_SWAP_MODEL = SWAP_MODELS[0].id


def available_swap_models(models_dir: Path) -> list[SwapModelInfo]:
    return [info for info in SWAP_MODELS if info.is_available(models_dir)]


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
