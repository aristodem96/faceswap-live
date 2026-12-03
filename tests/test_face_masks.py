from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from faceswap.core.face_masks import (
    FACE_REGIONS,
    OCCLUDER_FILE,
    PARSER_FILE,
    FaceParser,
    Occluder,
    lazy_face_parser,
    soften,
)
from faceswap.core.models import default_models_dir


class FakeSession:
    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self.feeds: list[dict[str, Any]] = []

    def run(self, names: Any, feed: dict[str, Any]) -> list[np.ndarray]:
        self.feeds.append(feed)
        return [self.output]


def fake_masker(cls: Any, output: np.ndarray) -> Any:
    masker = object.__new__(cls)
    masker._session = FakeSession(output)
    masker._input, masker._output, masker.name = "input", "output", "fake"
    return masker


def test_soften_keeps_inside_drops_outside_and_resizes() -> None:
    hard = np.zeros((256, 256), np.float32)
    hard[64:192, 64:192] = 1.0
    soft = soften(hard, 128)
    assert soft.shape == (128, 128) and soft.dtype == np.float32
    assert soft[64, 64] == pytest.approx(1.0, abs=1e-3) and soft[5, 5] == 0.0
    assert soft.min() >= 0.0 and soft.max() <= 1.0
    assert soft[64, 33] < 0.5  # edge pulled inside the region (32 = the hard edge at 128)


def test_occluder_feeds_nhwc_bgr_unit_range_and_resizes_back() -> None:
    out = np.zeros((1, 256, 256, 1), np.float32)
    out[0, 32:224, 32:224, 0] = 1.0
    occluder = fake_masker(Occluder, out)
    crop = np.full((128, 128, 3), (255, 0, 0), np.uint8)  # pure blue, BGR
    mask = occluder.mask(crop)
    blob = occluder._session.feeds[0]["input"]
    assert blob.shape == (1, 256, 256, 3) and blob.dtype == np.float32
    assert blob[0, 0, 0].tolist() == [1.0, 0.0, 0.0]  # channel order kept (BGR)
    assert mask.shape == (128, 128) and mask[64, 64] == pytest.approx(1.0, abs=1e-3)


def test_parser_normalizes_rgb_imagenet_and_keeps_face_regions() -> None:
    logits = np.zeros((1, 19, 512, 512), np.float32)
    logits[0, 17] = 1.0  # hair everywhere …
    logits[0, 1, 128:384, 128:384] = 2.0  # … skin in the middle
    parser = fake_masker(FaceParser, logits)
    crop = np.full((256, 256, 3), (0, 0, 255), np.uint8)  # pure red, BGR
    mask = parser.mask(crop)
    blob = parser._session.feeds[0]["input"]
    assert blob.shape == (1, 3, 512, 512)
    assert blob[0, :, 0, 0] == pytest.approx(
        [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225], abs=1e-4
    )  # RGB order, ImageNet mean/std
    assert mask.shape == (256, 256)
    assert mask[128, 128] == pytest.approx(1.0, abs=1e-3) and mask[10, 10] == 0.0
    assert 1 in FACE_REGIONS and 17 not in FACE_REGIONS  # skin yes, hair no


def test_face_parser_never_on_the_gpu(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        lazy_face_parser(tmp_path, compute_units="CPUAndGPU")


def real_face_crop(size: int) -> np.ndarray:
    import insightface

    from faceswap.core.align import align_face
    from faceswap.core.detector import FaceDetector

    path = Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"
    image = cv2.imread(str(path))
    face = FaceDetector(default_models_dir() / "buffalo_l").detect(image)[0]
    return align_face(image, face.kps, size)[0]


@pytest.mark.models
@pytest.mark.parametrize("cls,file", [(Occluder, OCCLUDER_FILE), (FaceParser, PARSER_FILE)])
def test_real_mask_covers_the_face_center_not_the_corners(cls: Any, file: str) -> None:
    path = default_models_dir() / file
    if not path.is_file():
        pytest.skip(f"{file} not downloaded")
    masker = cls(
        path, providers=[("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndNeuralEngine"})]
    )
    mask = masker.mask(real_face_crop(256))
    assert mask.shape == (256, 256)
    assert mask[150, 128] > 0.9  # nose / cheeks
    assert max(mask[0, 0], mask[0, 255], mask[255, 0], mask[255, 255]) < 0.1
    assert 0.2 < float(mask.mean()) < 0.8
