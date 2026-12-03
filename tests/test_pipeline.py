from __future__ import annotations

import numpy as np

from faceswap.config import AppConfig
from faceswap.core.capture import CapturedFrame
from faceswap.core.detector import Detector
from faceswap.core.errors import FaceSwapError, ModelNotFoundError
from faceswap.core.frame_slot import LatestSlot
from faceswap.core.models import LazyModel
from faceswap.core.pipeline import Pipeline, PipelineSettings, pipeline_settings
from faceswap.core.source_faces import SourceFace
from faceswap.core.swapper import Swapper
from tests.fakes import FakeDetector, FakeSwapper


def frame(seq: int = 1) -> CapturedFrame:
    return CapturedFrame(seq=seq, t_capture_ns=0, image=np.zeros((48, 64, 3), np.uint8))


def make_pipeline(
    detector: LazyModel[Detector] | None,
    errors: list[FaceSwapError] | None = None,
    swapper: LazyModel[Swapper] | None = None,
) -> Pipeline:
    return Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=detector,
        swapper=swapper,
        on_error=None if errors is None else errors.append,
    )


def ready(model: object) -> LazyModel:  # type: ignore[type-arg]
    lazy: LazyModel[object] = LazyModel("m", lambda: model)
    lazy.wait(2.0)
    return lazy


def make_source() -> SourceFace:
    from pathlib import Path

    return SourceFace(
        path=Path("x.png"),
        embedding=np.ones(512, np.float32) / np.sqrt(512),
        thumbnail=np.zeros((96, 96, 3), np.uint8),
        faces_in_photo=1,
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
    src = make_source()
    no_boxes = AppConfig(show_face_boxes=False)
    assert pipeline_settings(AppConfig(show_face_boxes=True), None).detect_faces
    assert not pipeline_settings(no_boxes, None).detect_faces
    assert not pipeline_settings(AppConfig(), None, detector_available=False).detect_faces
    # Swap needs detection even when boxes are hidden.
    s = pipeline_settings(no_boxes, src)
    assert s.swap and s.detect_faces and s.source is src
    assert not pipeline_settings(AppConfig(swap_enabled=False), src).swap
    assert not pipeline_settings(no_boxes, src, swapper_available=False).swap
    assert not pipeline_settings(no_boxes, src, detector_available=False).swap


def test_swap_stage_modifies_a_copy_and_caches_latent() -> None:
    swapper = FakeSwapper()
    pipeline = make_pipeline(ready(FakeDetector()), swapper=ready(swapper))
    source = make_source()
    pipeline.settings = PipelineSettings(detect_faces=True, swap=True, source=source)
    f = frame()
    r1 = pipeline.process(f)
    r2 = pipeline.process(frame(2))
    assert "swap" in r1.timings_ms and r1.status == ""
    assert r1.image is not f.image and int(r1.image.max()) == 255
    assert int(f.image.max()) == 0, "captured frame must stay untouched"
    assert len(swapper.latents) == 1, "latent computed once per source"
    assert int(r2.image.max()) == 255
    pipeline.settings = PipelineSettings(detect_faces=True, swap=True, source=make_source())
    pipeline.process(frame(3))
    assert len(swapper.latents) == 2, "new source -> new latent"


def test_swapper_loading_and_failure_status() -> None:
    import threading

    gate = threading.Event()

    def slow() -> Swapper:
        gate.wait(2.0)
        return FakeSwapper()

    pipeline = make_pipeline(ready(FakeDetector()), swapper=LazyModel("sw", slow))
    pipeline.settings = PipelineSettings(detect_faces=True, swap=True, source=make_source())
    assert pipeline.process(frame()).status == "Loading face swapper…"
    gate.set()

    def broken() -> Swapper:
        raise ModelNotFoundError("no inswapper_128.onnx")

    errors: list[FaceSwapError] = []
    lazy: LazyModel[Swapper] = LazyModel("sw", broken)
    lazy.wait(2.0)
    pipeline = make_pipeline(ready(FakeDetector()), errors, swapper=lazy)
    pipeline.settings = PipelineSettings(detect_faces=True, swap=True, source=make_source())
    r = pipeline.process(frame())
    pipeline.process(frame(2))
    assert r.status == "Face swapper unavailable"
    assert int(r.image.max()) == 0
    assert len(errors) == 1
