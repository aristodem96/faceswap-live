from __future__ import annotations

import numpy as np

from faceswap.config import AppConfig
from faceswap.core.capture import CapturedFrame
from faceswap.core.detector import Detector
from faceswap.core.errors import FaceSwapError, ModelNotFoundError
from faceswap.core.frame_slot import LatestSlot
from faceswap.core.models import LazyModel
from faceswap.core.pipeline import Pipeline, PipelineSettings, pipeline_settings
from tests.fakes import FakeDetector


def frame(seq: int = 1) -> CapturedFrame:
    return CapturedFrame(seq=seq, t_capture_ns=0, image=np.zeros((48, 64, 3), np.uint8))


def make_pipeline(
    detector: LazyModel[Detector] | None, errors: list[FaceSwapError] | None = None
) -> Pipeline:
    return Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=detector,
        on_error=None if errors is None else errors.append,
    )


def test_passthrough_without_detector() -> None:
    result = make_pipeline(None).process(frame())
    assert result.faces == () and result.timings_ms == {} and result.status == ""


def test_detect_stage_produces_faces_and_timing() -> None:
    fake = FakeDetector()
    lazy: LazyModel[Detector] = LazyModel("det", lambda: fake)
    lazy.wait(2.0)
    result = make_pipeline(lazy).process(frame())
    assert len(result.faces) == 1
    assert "detect" in result.timings_ms
    assert result.image.shape == (48, 64, 3)


def test_detection_can_be_switched_off_at_runtime() -> None:
    fake = FakeDetector()
    lazy: LazyModel[Detector] = LazyModel("det", lambda: fake)
    lazy.wait(2.0)
    pipeline = make_pipeline(lazy)
    pipeline.settings = PipelineSettings(detect_faces=False)
    result = pipeline.process(frame())
    assert result.faces == () and fake.calls == 0


def test_loading_detector_shows_status() -> None:
    import threading

    release = threading.Event()

    def slow() -> Detector:
        release.wait(2.0)
        return FakeDetector()

    lazy: LazyModel[Detector] = LazyModel("det", slow)
    result = make_pipeline(lazy).process(frame())
    assert result.status.startswith("Loading face detector")
    assert result.faces == ()
    release.set()


def test_detector_error_reported_once() -> None:
    def broken() -> Detector:
        raise ModelNotFoundError("no det_10g.onnx")

    lazy: LazyModel[Detector] = LazyModel("det", broken)
    lazy.wait(2.0)
    errors: list[FaceSwapError] = []
    pipeline = make_pipeline(lazy, errors)
    for i in range(3):
        result = pipeline.process(frame(i + 1))
        assert result.status == "Face detector unavailable"
    assert len(errors) == 1 and isinstance(errors[0], ModelNotFoundError)


def test_detection_runs_only_when_faces_are_needed() -> None:
    assert pipeline_settings(AppConfig(show_face_boxes=True)).detect_faces
    assert not pipeline_settings(AppConfig(show_face_boxes=False)).detect_faces
    assert not pipeline_settings(AppConfig(), detector_available=False).detect_faces
