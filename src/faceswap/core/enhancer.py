"""Face enhancement (M7): GFPGAN / GPEN ONNX restore the swapped face at a higher resolution.

inswapper outputs 128x128, which is upscaled ~2x when pasted at webcam size (soft skin, blurry
eyes/teeth). An enhancer re-renders the face at 256 (GPEN) or 512 (GFPGAN) px. It runs after the
swapped face was pasted into the frame, on an FFHQ-aligned crop, and is blended back only inside
the swap mask (so ears, hair, background and a kept mouth stay as they were) with a user
"strength" (DECISIONS D31).

Both models: RGB in [-1, 1], NCHW, static size; output the same.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from faceswap.core.align import umeyama_similarity
from faceswap.core.coreml_cache import with_model_cache
from faceswap.core.errors import ModelLoadError
from faceswap.core.models import LazyModel, require_files
from faceswap.core.ort_options import session_options
from faceswap.core.swapper import COREML_OPTIONS, FloatArray, Frame, Matrix, Provider, paste_back
from faceswap.core.system_info import ANY_APPLE_SILICON, TIER_MAX, TIER_PRO, Requirement

logger = logging.getLogger(__name__)

# FFHQ 5-point template (GFPGAN's face_template / 512), used by GFPGAN, GPEN, CodeFormer.
FFHQ_TEMPLATE = np.array(
    [
        [0.37691676, 0.46864664],
        [0.62285697, 0.46912813],
        [0.50123859, 0.61331904],
        [0.39308822, 0.72541100],
        [0.61150205, 0.72490465],
    ],
    dtype=np.float64,
)


class Enhancer(Protocol):
    """Adapter: FFHQ-aligned BGR crop (size x size) in → enhanced crop out."""

    name: str
    size: int

    def enhance(self, crop: Frame) -> Frame: ...


@dataclass(frozen=True, slots=True)
class EnhancerInfo:
    id: str
    label: str
    file: str
    description: str
    license: str
    # Fast enough on the Neural Engine to run there next to the GPU swap (GPEN 58 ms; GFPGAN
    # 610 ms on the ANE vs 115 ms on the GPU).
    neural_engine: bool = False
    requirement: Requirement = ANY_APPLE_SILICON
    # ms per face on the M3 Pro where it runs (ANE for neural_engine, else GPU), incl. pre/post;
    # scaled to other Macs by the measured swap time (core.perf_probe, D45).
    ref_ms: float = 100.0

    def is_available(self, models_dir: Path) -> bool:
        return (models_dir / self.file).is_file()


ENHANCERS: tuple[EnhancerInfo, ...] = (
    EnhancerInfo(
        id="gpen_bfr_256",
        label="GPEN 256",
        file="gpen_bfr_256.onnx",
        description="Light enhancer (256 px). Sharper eyes, skin and teeth; about 40% fewer FPS.",
        license="GPEN (Alibaba): academic / non-commercial use only",
        neural_engine=True,
        ref_ms=70.0,
        requirement=Requirement(
            TIER_PRO, 16, "M Pro+ · 16 GB", "On base chips (MacBook Air) expect ~8-10 fps."
        ),
    ),
    EnhancerInfo(
        id="gfpgan_1.4",
        label="GFPGAN 1.4",
        file="gfpgan_1.4.onnx",
        description="Strongest enhancer (512 px), the most detail; about 3x fewer FPS. "
        "Best for recordings.",
        license="GFPGAN (Tencent ARC): Apache-2.0; StyleGAN2 parts under the NVIDIA license",
        ref_ms=115.0,
        requirement=Requirement(
            TIER_MAX, 16, "M Max+ · 16 GB · for recordings", "~6 fps on an M3 Pro."
        ),
    ),
)
DEFAULT_ENHANCER = ENHANCERS[0].id


def find_enhancer(enhancer_id: str) -> EnhancerInfo | None:
    return next((e for e in ENHANCERS if e.id == enhancer_id), None)


def ffhq_matrix(kps: NDArray[Any], size: int) -> Matrix:
    """frame → FFHQ-aligned crop (size x size) for 5 landmarks."""
    return umeyama_similarity(kps, FFHQ_TEMPLATE * size)


def mask_to_crop(
    mask: FloatArray, swap_matrix: Matrix, enh_matrix: Matrix, size: int
) -> FloatArray:
    """Re-map a blend mask from the swap crop into the enhancer crop: enh ∘ swap⁻¹."""
    inv = cv2.invertAffineTransform(swap_matrix)
    a = enh_matrix[:, :2] @ inv[:, :2]
    b = enh_matrix[:, :2] @ inv[:, 2] + enh_matrix[:, 2]
    composed = np.hstack([a, b[:, None]])
    warped = cv2.warpAffine(mask, composed, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.asarray(warped, dtype=np.float32)


def _coreml_ready_bytes(model_path: Path) -> bytes:
    """Model bytes with initializers removed from the graph inputs (old exports list every weight
    as an overridable input; ORT then cannot treat them as constants). Done in memory, once."""
    import onnx

    model = onnx.load(str(model_path))
    weights = {init.name for init in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in weights]
    if len(inputs) != len(model.graph.input):
        del model.graph.input[:]
        model.graph.input.extend(inputs)
    return bytes(model.SerializeToString())


class OnnxFaceEnhancer:
    def __init__(self, model_path: Path, *, providers: list[Provider] | None = None) -> None:
        require_files(model_path.parent, [model_path.name])
        import onnxruntime as ort

        t0 = time.perf_counter()
        try:
            options = session_options()
            if providers is None:
                providers = [("CoreMLExecutionProvider", COREML_OPTIONS), "CPUExecutionProvider"]
            # Loaded from bytes (see _coreml_ready_bytes): the variant names that change.
            providers = with_model_cache(providers, model_path, variant="weights-not-inputs-v1")
            self._session = ort.InferenceSession(
                _coreml_ready_bytes(model_path), options, providers=providers
            )
        except Exception as exc:
            raise ModelLoadError(f"Cannot initialize face enhancer {model_path}: {exc}") from exc
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self.size = int(inp.shape[2])
        self.name = model_path.stem
        self.providers: list[str] = list(self._session.get_providers())
        logger.info(
            "Face enhancer %s (%d px) ready in %.1fs, providers=%s",
            self.name,
            self.size,
            time.perf_counter() - t0,
            self.providers,
        )

    def enhance(self, crop: Frame) -> Frame:
        """FFHQ-aligned BGR crop (size x size) → enhanced BGR crop."""
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = (rgb / 127.5 - 1.0).transpose(2, 0, 1)[None]
        out = self._session.run(None, {self._input_name: np.ascontiguousarray(blob)})[0][0]
        rgb_out = (np.clip(out, -1.0, 1.0) + 1.0) * 127.5
        bgr = cv2.cvtColor(rgb_out.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(np.clip(bgr + 0.5, 0, 255).astype(np.uint8))


def enhance_face(
    enhancer: Enhancer,
    frame: Frame,
    kps: NDArray[Any],
    swap_mask: FloatArray,
    swap_matrix: Matrix,
    strength: float,
) -> None:
    """Enhance one (already swapped) face in `frame` in place, only inside `swap_mask`."""
    size = enhancer.size
    matrix = ffhq_matrix(kps, size)
    warped = cv2.warpAffine(frame, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    crop: Frame = np.asarray(warped, np.uint8)
    alpha = mask_to_crop(swap_mask, swap_matrix, matrix, size)
    if strength < 1.0:
        alpha *= np.float32(strength)
    enhanced = enhancer.enhance(crop)
    paste_back(frame, enhanced, matrix, alpha)


def lazy_face_enhancer(
    models_dir: Path, enhancer_id: str, *, compute_units: str = "CPUAndGPU"
) -> LazyModel[Enhancer]:
    info = find_enhancer(enhancer_id) or ENHANCERS[0]

    def load() -> Enhancer:
        options = dict(COREML_OPTIONS, MLComputeUnits=compute_units)
        return OnnxFaceEnhancer(
            models_dir / info.file,
            providers=[("CoreMLExecutionProvider", options), "CPUExecutionProvider"],
        )

    return LazyModel(f"face enhancer {info.label}", load)
