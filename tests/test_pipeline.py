from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from faceswap.config import AppConfig
from faceswap.core.capture import CapturedFrame
from faceswap.core.detector import Detector
from faceswap.core.errors import FaceSwapError, ModelNotFoundError
from faceswap.core.frame_slot import LatestSlot
from faceswap.core.models import LazyModel
from faceswap.core.mouth_mask import OUTER_LIPS
from faceswap.core.pipeline import Pipeline, PipelineSettings, ProcessedFrame, pipeline_settings
from faceswap.core.source_faces import SourceFace
from faceswap.core.swapper import Swapper
from tests.fakes import FakeDetector, FakeSwapper, wait_until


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


def test_faces_keep_track_id_and_tracker_resets_when_detection_stops() -> None:
    pipeline = make_pipeline(ready(FakeDetector()))
    first = pipeline.process(frame(1)).faces
    second = pipeline.process(CapturedFrame(2, 33_000_000, frame().image)).faces
    assert first[0].track_id == second[0].track_id == 1
    pipeline.settings = PipelineSettings(detect_faces=False)
    pipeline.process(frame(3))
    pipeline.settings = PipelineSettings(detect_faces=True)
    assert pipeline.process(frame(4)).faces[0].track_id == 2


def test_pipeline_settings_pass_smoothing_flag() -> None:
    config = AppConfig(smooth_landmarks=False)
    assert pipeline_settings(config, None).smooth_landmarks is False


def test_inline_swap_generates_every_frame_from_itself() -> None:
    swapper = FakeSwapper()
    pipeline = make_pipeline(ready(FakeDetector()), swapper=ready(swapper))
    pipeline.settings = PipelineSettings(detect_faces=True, swap=True, source=make_source())
    for seq in (1, 2, 3):
        result = pipeline.process(frame(seq))
        assert result is not None and int(result.image.max()) == 255
    assert swapper.generated == 3
    assert {"detect", "align", "queue", "swap"} <= set(result.timings_ms)


class SlowSwapper(FakeSwapper):
    def generate(self, aligned: Any, latent: Any) -> Any:
        time.sleep(0.03)
        return super().generate(aligned, latent)


def test_workers_swap_in_parallel_and_publish_in_order() -> None:
    published: list[int] = []
    lock = threading.Lock()

    def on_result(result: ProcessedFrame) -> None:
        with lock:
            published.append(result.seq)

    inp: LatestSlot[CapturedFrame] = LatestSlot()
    a, b = SlowSwapper(), SlowSwapper()
    pipeline = Pipeline(
        inp,
        LatestSlot(),
        on_result,
        detector=ready(FakeDetector()),
        swapper=ready(a),
        extra_swappers=[ready(b)],
        settings=PipelineSettings(detect_faces=True, swap=True, source=make_source()),
    )
    pipeline.start()
    try:
        for seq in range(1, 31):
            inp.put(CapturedFrame(seq, seq * 10_000_000, frame().image))
            time.sleep(0.01)
        assert wait_until(lambda: len(published) >= 5)
    finally:
        pipeline.stop()
    with lock:
        seqs = list(published)
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)  # strictly in capture order
    assert a.generated > 0 and b.generated > 0  # both workers were used
    assert a.generated + b.generated == len(seqs) + pipeline.stale_results


def test_swap_disabled_publishes_captured_frame_unchanged() -> None:
    pipeline = make_pipeline(ready(FakeDetector()), swapper=ready(FakeSwapper()))
    f = frame()
    result = pipeline.process(f)
    assert result is not None and result.image is f.image


def test_presenter_publishes_in_order_after_delay() -> None:
    from faceswap.core.pipeline import Presenter

    published: list[tuple[int, int]] = []
    presenter = Presenter(lambda r: published.append((r.seq, time.perf_counter_ns())))
    presenter.start()
    try:
        now = time.perf_counter_ns()
        image = frame().image

        def result(seq: int, latency_ms: float) -> ProcessedFrame:
            t_capture = now + seq * 10_000_000
            return ProcessedFrame(seq, t_capture, t_capture + int(latency_ms * 1e6), image)

        # Out of order: frame 2 (fast worker) finishes before frame 1 (slow worker).
        presenter.add(result(2, 20))
        presenter.add(result(1, 60))
        presenter.add(result(3, 20))
        assert wait_until(lambda: len(published) == 3)
    finally:
        presenter.stop()
    assert [seq for seq, _ in published] == [1, 2, 3]
    delay_ns = presenter.delay_ns
    assert delay_ns >= 60_000_000
    for seq, t_pub in published:
        assert t_pub >= now + seq * 10_000_000 + 0.9 * 20_000_000  # never before capture + delay


class FakeLandmarker:
    """106 points spread over the face box: outline covers the box, chin at the bottom."""

    def __init__(self) -> None:
        self.calls = 0

    def landmarks(self, image: Any, bbox: Any) -> Any:
        self.calls += 1
        x1, y1, x2, y2 = (float(v) for v in bbox)
        pts = np.zeros((106, 2), np.float32)
        t = np.linspace(np.pi, 0, 33)
        pts[:33, 0] = (x1 + x2) / 2 + (x2 - x1) / 2 * np.cos(t)
        pts[:33, 1] = (y1 + y2) / 2 + (y2 - y1) / 2 * np.sin(t)
        pts[33:] = [(x1 + x2) / 2, y1 + (y2 - y1) * 0.3]
        # Outer lips: an ellipse low in the box (center x, 78% height), in contour path order.
        a = np.linspace(np.pi, -np.pi, len(OUTER_LIPS), endpoint=False)
        pts[list(OUTER_LIPS), 0] = (x1 + x2) / 2 + (x2 - x1) * 0.15 * np.cos(a)
        pts[list(OUTER_LIPS), 1] = y1 + (y2 - y1) * 0.78 - (y2 - y1) * 0.05 * np.sin(a)
        return pts


def test_landmarks_mask_is_used_when_available() -> None:
    landmarker = FakeLandmarker()
    swapper = FakeSwapper()
    pipeline = Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=ready(FakeDetector()),
        landmarker=ready(landmarker),
        swapper=ready(swapper),
        settings=PipelineSettings(detect_faces=True, swap=True, source=make_source()),
    )
    result = pipeline.process(frame())
    assert result is not None and landmarker.calls == 1
    assert "landmarks" in result.timings_ms and int(result.image.max()) == 255


def test_oval_mask_skips_landmarks() -> None:
    landmarker = FakeLandmarker()
    pipeline = Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=ready(FakeDetector()),
        landmarker=ready(landmarker),
        swapper=ready(FakeSwapper()),
        settings=PipelineSettings(
            detect_faces=True, swap=True, source=make_source(), mask_shape="oval"
        ),
    )
    result = pipeline.process(frame())
    assert result is not None and int(result.image.max()) == 255
    assert landmarker.calls == 0 and "landmarks" not in result.timings_ms


def test_removed_mask_shape_in_config_falls_back_to_oval() -> None:
    config = AppConfig(mask_shape="square")  # saved by an older version
    assert pipeline_settings(config, make_source()).mask_shape == "oval"


def run_mouth(mask_shape: str, mouth: bool) -> tuple[Any, FakeLandmarker]:
    landmarker = FakeLandmarker()
    pipeline = Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=ready(FakeDetector()),
        landmarker=ready(landmarker),
        swapper=ready(FakeSwapper()),
        settings=PipelineSettings(
            detect_faces=True,
            swap=True,
            source=make_source(),
            mask_shape=mask_shape,
            mouth_mask=mouth,
            mouth_size=1.0,
            mouth_feather=0.0,
        ),
    )
    image = np.zeros((480, 640, 3), np.uint8)  # face box 160..480 x 120..360 (FakeDetector)
    result = pipeline.process(CapturedFrame(seq=1, t_capture_ns=0, image=image))
    assert result is not None
    return result.image, landmarker


def test_mouth_mask_keeps_original_mouth() -> None:
    mouth_center, cheek = (int(120 + 240 * 0.78), 320), (int(120 + 240 * 0.6), 260)
    for shape in ("outline", "oval"):
        swapped, landmarker = run_mouth(shape, mouth=True)
        assert landmarker.calls == 1  # the oval needs landmarks only for the mouth
        assert swapped[mouth_center].max() == 0, shape  # original (black) mouth
        assert swapped[cheek].min() == 255, shape  # swapped (white) face around it
        plain, _ = run_mouth(shape, mouth=False)
        assert plain[mouth_center].min() == 255, shape


def test_mouth_settings_from_config_percent() -> None:
    config = AppConfig(mouth_mask=True, mouth_mask_size=150, mouth_mask_blur=999)
    settings = pipeline_settings(config, make_source())
    assert settings.mouth_mask and settings.mouth_size == 1.5
    assert settings.mouth_feather == 0.5  # clamped
    assert pipeline_settings(AppConfig(mouth_mask_size=10), None).mouth_size == 1.0


def run_with_enhancer(enhancer: LazyModel[Any] | None, strength: float = 1.0) -> Any:
    pipeline = Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=ready(FakeDetector()),
        swapper=ready(FakeSwapper()),
        settings=PipelineSettings(
            detect_faces=True,
            swap=True,
            source=make_source(),
            enhancer=enhancer,
            enhance_strength=strength,
        ),
    )
    result = pipeline.process(frame())
    assert result is not None
    return result


def test_enhancer_runs_after_swap_when_enabled() -> None:
    from tests.test_enhancer import WhiteEnhancer

    enhancer = WhiteEnhancer(64)
    result = run_with_enhancer(ready(enhancer))
    assert enhancer.calls == 1 and "enhance" in result.timings_ms
    zero = WhiteEnhancer(64)
    result = run_with_enhancer(ready(zero), strength=0.0)
    assert zero.calls == 0 and "enhance" not in result.timings_ms


def test_swap_goes_on_while_enhancer_loads_or_failed() -> None:
    import threading

    gate = threading.Event()

    def slow() -> Any:
        gate.wait(5)
        raise ModelNotFoundError("Missing model file(s): gpen_bfr_256.onnx")

    loading: LazyModel[Any] = LazyModel("enh", slow)
    loading.get()  # start loading
    result = run_with_enhancer(loading)
    assert int(result.image.max()) == 255 and "enhance" not in result.timings_ms
    assert result.status == "Loading face enhancer…"
    gate.set()
    loading.wait(5)
    result = run_with_enhancer(loading)
    assert result.status == "Face enhancer unavailable" and int(result.image.max()) == 255


def test_enhance_strength_from_config() -> None:
    settings = pipeline_settings(AppConfig(enhance_strength=40), make_source())
    assert settings.enhance_strength == 0.4 and settings.enhancer is None


def test_running_pipeline_enhances_in_own_stage_only_when_parallel() -> None:
    from tests.test_enhancer import WhiteEnhancer

    for parallel in (True, False):
        results: list[ProcessedFrame] = []
        inp: LatestSlot[CapturedFrame] = LatestSlot()
        enhancer = WhiteEnhancer(64)
        pipeline = Pipeline(
            inp,
            LatestSlot(),
            results.append,
            detector=ready(FakeDetector()),
            swapper=ready(FakeSwapper()),
            settings=PipelineSettings(
                detect_faces=True,
                swap=True,
                source=make_source(),
                enhancer=ready(enhancer),
                enhance_parallel=parallel,
            ),
        )
        pipeline.start()
        try:
            for seq in range(1, 11):
                inp.put(CapturedFrame(seq, seq * 10_000_000, frame().image))
                time.sleep(0.01)
            assert wait_until(lambda r=results: len(r) >= 3)  # type: ignore[misc]
        finally:
            pipeline.stop()
        assert enhancer.calls >= 3 and all("enhance" in r.timings_ms for r in results)
        # Own stage → it waited in the enhance queue; same unit → ran right after the swap.
        assert all(("enh wait" in r.timings_ms) is parallel for r in results)
        seqs = [r.seq for r in results]
        assert seqs == sorted(seqs)


class SometimesNoFace(FakeDetector):
    def __init__(self) -> None:
        super().__init__()
        self.empty = False

    def detect(self, image: Any) -> list[Any]:
        return [] if self.empty else super().detect(image)


def test_no_face_status_after_a_short_delay() -> None:
    from faceswap.core.pipeline import NO_FACE_STATUS

    detector = SometimesNoFace()
    pipeline = make_pipeline(ready(detector), swapper=ready(FakeSwapper()))
    pipeline.settings = PipelineSettings(detect_faces=True, swap=True, source=make_source())
    image = np.zeros((48, 64, 3), np.uint8)

    def at(seq: int, t_s: float) -> str:
        return pipeline.process(CapturedFrame(seq, int(t_s * 1e9), image)).status

    assert at(1, 0.0) == ""
    detector.empty = True
    # The tracker coasts a lost face for a few frames, then the delay starts counting.
    early = [at(seq, seq * 0.033) for seq in range(2, 12)]  # ~0.3 s without a face
    assert all(status == "" for status in early)  # a short gap does not flash a message
    assert at(40, 1.5) == NO_FACE_STATUS
    detector.empty = False
    assert at(41, 1.53) == ""
    pipeline.settings = PipelineSettings(detect_faces=True, swap=False, source=make_source())
    detector.empty = True
    assert all(at(seq, seq * 0.1) == "" for seq in range(50, 70))  # only while swapping


class HalfMasker:
    """Occlusion-style mask: only the right half of the crop is 'visible face'."""

    name = "half"

    def __init__(self) -> None:
        self.calls = 0
        self.threads: set[str] = set()

    def mask(self, crop: Any) -> Any:
        self.calls += 1
        self.threads.add(threading.current_thread().name)
        mask = np.zeros(crop.shape[:2], np.float32)
        mask[:, crop.shape[1] // 2 :] = 1.0
        return mask


def run_masked(**settings: Any) -> ProcessedFrame:
    pipeline = Pipeline(
        LatestSlot(),
        LatestSlot(),
        detector=ready(FakeDetector()),
        swapper=ready(FakeSwapper()),
        settings=PipelineSettings(detect_faces=True, swap=True, source=make_source(), **settings),
    )
    image = np.zeros((480, 640, 3), np.uint8)  # face box 160..480 x 120..360 (FakeDetector)
    result = pipeline.process(CapturedFrame(seq=1, t_capture_ns=0, image=image))
    assert result is not None
    return result


def test_occlusion_mask_keeps_the_covered_part_of_the_face() -> None:
    occluder = HalfMasker()
    result = run_masked(occluder=ready(occluder))
    left, right = (int(120 + 240 * 0.6), 260), (int(120 + 240 * 0.6), 380)
    assert occluder.calls == 1 and "masks" in result.timings_ms
    assert result.image[left].max() == 0  # "hand" in front: camera pixels stay
    assert result.image[right].min() == 255  # visible face: swapped
    plain = run_masked()
    assert plain.image[left].min() == 255 and "masks" not in plain.timings_ms


def test_parsing_mask_replaces_the_shape_and_mouth_is_still_cut() -> None:
    from faceswap.core.pipeline import FaceCrop, blend_mask
    from faceswap.core.swapper import face_mask

    size = 128
    crop = np.zeros((size, size, 3), np.uint8)
    parsed = np.ones((size, size), np.float32)
    mouth = np.zeros((size, size), np.float32)
    mouth[90:100, 54:74] = 1.0
    fc = FaceCrop(crop, np.eye(2, 3), shape=None, mouth=mouth)
    mask = blend_mask(fc, size, None, parsed)
    assert mask[30, 20] > face_mask(size)[30, 20]  # wider than the oval (forehead corner)
    assert mask[0, 64] == 0.0 and mask[95, 64] == 0.0  # border trimmed, mouth cut out
    occlusion = np.zeros((size, size), np.float32)
    assert blend_mask(fc, size, occlusion, parsed).max() == 0.0  # occlusion wins


def test_color_match_recolors_the_swapped_face() -> None:
    result = run_masked(color_match=True)  # white swap output on a black camera face
    cheek = (int(120 + 240 * 0.6), 260)
    assert result.image[cheek].max() < 30
    assert run_masked().image[cheek].min() == 255


def test_swap_goes_on_while_a_mask_model_loads() -> None:
    gate = threading.Event()
    loading: LazyModel[Any] = LazyModel("occ", lambda: gate.wait(5) or HalfMasker())
    loading.get()
    result = run_masked(occluder=loading)
    assert result.status == "Loading occlusion mask…" and int(result.image.max()) == 255
    gate.set()


def test_mask_settings_from_config() -> None:
    occ, par = ready(HalfMasker()), ready(HalfMasker())
    settings = pipeline_settings(AppConfig(), make_source(), occluder=occ, parser=par)
    assert settings.occluder is None and settings.parser is None and not settings.color_match
    config = AppConfig(occlusion_mask=True, mask_shape="parsing", color_match=True)
    settings = pipeline_settings(config, make_source(), occluder=occ, parser=par)
    assert settings.occluder is occ and settings.parser is par and settings.color_match


def test_workers_compute_masks_on_their_own_thread() -> None:
    occluder = HalfMasker()
    results: list[ProcessedFrame] = []
    inp: LatestSlot[CapturedFrame] = LatestSlot()
    pipeline = Pipeline(
        inp,
        LatestSlot(),
        results.append,
        detector=ready(FakeDetector()),
        swapper=ready(FakeSwapper()),
        settings=PipelineSettings(
            detect_faces=True, swap=True, source=make_source(), occluder=ready(occluder)
        ),
    )
    pipeline.start()
    try:
        for seq in range(1, 8):
            inp.put(CapturedFrame(seq, seq * 10_000_000, frame().image))
            time.sleep(0.01)
        assert wait_until(lambda: len(results) >= 3)
    finally:
        pipeline.stop()
    assert all("masks" in r.timings_ms for r in results)
    assert occluder.threads and all(name.startswith("mask") for name in occluder.threads)
