"""Processing: newest captured frame → find faces → swap → publish (DECISIONS D24).

Stages run in parallel (one frame each, newest only):

    pipeline thread:  detect + track + align frame N+2  ──▶ SwapJob
    swap worker(s):   generate + paste frame N+1        ──▶ EnhanceJob (if an enhancer is on)
    enhance worker:   enhance frame N                   ──▶ publish

The enhancer runs on another compute unit than the swap (GPEN on the Neural Engine while inswapper
uses the GPU), so the extra stage costs latency, not frame rate (DECISIONS D31).

Every published frame is swapped from ITSELF (never re-uses a crop generated from an older frame:
that looked like a sliding sticker and lagged expressions, D22 → D24). Results are published in
capture order; a result older than one already published is dropped. Without running workers
(direct `process()` calls in tests) the swap runs inline.

With several workers of different speed (GPU ~56 ms, Neural Engine ~120 ms per face) results
finish out of order, so a `Presenter` publishes each frame at capture time + D, where D adapts to
the observed processing latency (p90). Output is then in order and evenly paced (D25).
"""

from __future__ import annotations

import heapq
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from faceswap.config import AppConfig
from faceswap.core.capture import CapturedFrame
from faceswap.core.detector import Detector
from faceswap.core.enhancer import Enhancer, enhance_face
from faceswap.core.errors import FaceSwapError
from faceswap.core.face_finder import FaceFinder
from faceswap.core.frame_slot import LatestSlot, SlotClosedError
from faceswap.core.job_pool import LatestJobPool
from faceswap.core.landmarks import Landmarker, face_outline, region_mask
from faceswap.core.models import LazyModel
from faceswap.core.mouth_mask import (
    DEFAULT_FEATHER,
    DEFAULT_SIZE,
    FEATHER_RANGE,
    SIZE_RANGE,
    cut_out,
    mouth_mask,
)
from faceswap.core.source_faces import SourceFace
from faceswap.core.swapper import (
    MASK_SHAPES,
    FloatArray,
    Frame,
    Matrix,
    Swapper,
    face_mask,
    forehead_limit,
    paste_back,
)
from faceswap.core.tracker import OneEuroFilter, TrackedFace
from faceswap.utils.fps import FpsMeter, FrameLimiter, timed

logger = logging.getLogger(__name__)


def mouth_size_from_percent(percent: int) -> float:
    """UI/config percent (100 = exactly the lips) → contour scale, clamped to SIZE_RANGE."""
    return float(np.clip(percent / 100.0, *SIZE_RANGE))


def mouth_feather_from_percent(percent: int) -> float:
    """UI/config percent of the mouth width → feather fraction, clamped to FEATHER_RANGE."""
    return float(np.clip(percent / 100.0, *FEATHER_RANGE))


@dataclass(frozen=True, slots=True)
class PipelineSettings:
    """Immutable; the UI replaces the whole object (atomic reference swap, no locks needed)."""

    detect_faces: bool = True
    swap: bool = False
    source: SourceFace | None = None
    smooth_landmarks: bool = True
    mask_shape: str = "outline"  # core.swapper.MASK_SHAPES
    # Mouth mask (M5): keep the real mouth; size = lip contour scale, feather = edge / mouth width.
    mouth_mask: bool = False
    mouth_size: float = DEFAULT_SIZE
    mouth_feather: float = DEFAULT_FEATHER
    # Face enhancer (M7): None = off; strength = blend of the enhanced face, 0..1.
    enhancer: LazyModel[Enhancer] | None = None
    enhance_strength: float = 0.7
    # True when the enhancer runs on another compute unit than the swap (GPEN on the Neural
    # Engine): then it is a separate pipeline stage. On the same GPU a separate stage only adds
    # contention and latency (measured: GFPGAN 4.7 → 3.4 fps), so it runs right after the swap.
    enhance_parallel: bool = False
    # Performance mode "light" (D44): process at most this many frames per second; 0 = all.
    max_fps: float = 0.0


NO_FACE_STATUS = "No face in view: showing the camera as is"
NO_FACE_DELAY_S = 0.5


def enhance_strength_from_percent(percent: int) -> float:
    return float(np.clip(percent / 100.0, 0.0, 1.0))


def pipeline_settings(
    config: AppConfig,
    source: SourceFace | None,
    *,
    detector_available: bool = True,
    swapper_available: bool = True,
    enhancer: LazyModel[Enhancer] | None = None,
    enhance_parallel: bool = False,
    max_fps: float = 0.0,
) -> PipelineSettings:
    """Derive which stages run from user-facing settings.

    Detection is not a user switch: it runs only when something consumes faces — the debug
    face view or the swap (DECISIONS D17).
    """
    swap = config.swap_enabled and source is not None and swapper_available and detector_available
    detect = (config.show_face_boxes or swap) and detector_available
    return PipelineSettings(
        detect_faces=detect,
        swap=swap,
        source=source,
        smooth_landmarks=config.smooth_landmarks,
        # Unknown/removed shapes in an old config (e.g. "square") → default oval.
        mask_shape=config.mask_shape if config.mask_shape in MASK_SHAPES else MASK_SHAPES[0],
        mouth_mask=config.mouth_mask,
        mouth_size=mouth_size_from_percent(config.mouth_mask_size),
        mouth_feather=mouth_feather_from_percent(config.mouth_mask_blur),
        enhancer=enhancer,
        enhance_strength=enhance_strength_from_percent(config.enhance_strength),
        enhance_parallel=enhance_parallel,
        max_fps=max_fps,
    )


@dataclass(frozen=True, slots=True)
class ProcessedFrame:
    seq: int  # seq of the source CapturedFrame
    t_capture_ns: int
    t_done_ns: int  # time.perf_counter_ns() when processing finished
    image: Frame  # BGR, same size as the captured frame
    timings_ms: dict[str, float] = field(default_factory=dict)
    faces: tuple[TrackedFace, ...] = ()  # in `image` pixel coordinates, smoothed
    status: str = ""  # short human-readable note for the overlay ("Loading face detector…")


@dataclass(frozen=True, slots=True)
class SwapJob:
    frame: CapturedFrame
    faces: tuple[TrackedFace, ...]
    # Per face: aligned crop, frame→crop matrix, blend mask in crop space (None → default ellipse).
    crops: tuple[tuple[Frame, Matrix, FloatArray | None], ...]
    latent: FloatArray
    timings_ms: dict[str, float]
    status: str
    t_submit_ns: int
    enhancer: Enhancer | None = None
    enhance_strength: float = 1.0
    enhance_parallel: bool = False


@dataclass(frozen=True, slots=True)
class EnhanceJob:
    swapped: ProcessedFrame
    job: SwapJob
    crop_size: int  # swap crop size (for the default oval mask)
    t_submit_ns: int  # 0 = inline (no queue)


class Presenter:
    """Publishes results in capture order at `t_capture + delay` (adaptive delay, D25)."""

    WINDOW = 90  # results used for the latency estimate (~3-5 s)
    MARGIN_NS = 3_000_000
    MAX_DELAY_NS = 400_000_000

    def __init__(self, publish: Callable[[ProcessedFrame], None]) -> None:
        self._publish = publish
        self._cond = threading.Condition()
        self._heap: list[tuple[int, ProcessedFrame]] = []
        self._latencies: deque[int] = deque(maxlen=self.WINDOW)
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="presenter", daemon=True)
        self.delay_ns = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout_s)

    def add(self, result: ProcessedFrame) -> None:
        with self._cond:
            if self._stopped:
                return
            self._latencies.append(result.t_done_ns - result.t_capture_ns)
            ordered = sorted(self._latencies)
            p90 = ordered[min(int(len(ordered) * 0.9), len(ordered) - 1)]
            self.delay_ns = min(p90 + self.MARGIN_NS, self.MAX_DELAY_NS)
            heapq.heappush(self._heap, (result.seq, result))
            self._cond.notify()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                _, result = self._heap[0]
                wait_ns = result.t_capture_ns + self.delay_ns - time.perf_counter_ns()
                if wait_ns > 0:
                    self._cond.wait(wait_ns / 1e9)  # an older result may arrive meanwhile
                    continue
                heapq.heappop(self._heap)
            self._publish(result)


class Pipeline:
    def __init__(
        self,
        input_slot: LatestSlot[CapturedFrame],
        output_slot: LatestSlot[ProcessedFrame],
        on_result: Callable[[ProcessedFrame], None] | None = None,
        *,
        detector: LazyModel[Detector] | None = None,
        landmarker: LazyModel[Landmarker] | None = None,
        swapper: LazyModel[Swapper] | None = None,
        extra_swappers: Sequence[LazyModel[Swapper]] = (),
        settings: PipelineSettings | None = None,
        on_error: Callable[[FaceSwapError], None] | None = None,
    ) -> None:
        """`swapper` is the primary model (alignment, latent, one worker); every model in
        `extra_swappers` (same model, other compute unit) adds one more generation worker."""
        self._input = input_slot
        self._output = output_slot
        self._on_result = on_result
        self._on_error = on_error
        self._detector = detector
        self._swapper = swapper
        self._swappers = [swapper, *extra_swappers] if swapper is not None else []
        # Latent for the current source, computed once per source (identity-keyed).
        self._latent: tuple[SourceFace, FloatArray] | None = None
        self._finder = FaceFinder()
        self._landmarker = landmarker
        self._landmark_filters: dict[int, OneEuroFilter] = {}  # per track: 106-point smoothing
        self.settings = settings or PipelineSettings()
        self._reported: set[int] = set()  # ids of errors already reported (report once)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pool: LatestJobPool[SwapJob] | None = None
        self._enhance_pool: LatestJobPool[EnhanceJob] | None = None
        self._last_face_ns: int | None = None  # for the "No face in view" status
        self._presenter: Presenter | None = None
        self._publish_lock = threading.Lock()
        self._last_published = 0
        self.fps_meter = FpsMeter()  # published frames per second
        self.dropped_frames = 0  # captured frames skipped because the pipeline thread was busy
        self.limited_frames = 0  # captured frames skipped on purpose by the max_fps cap
        self._limiter = FrameLimiter()
        self.stale_results = 0  # swapped frames finished after a newer frame was published

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def dropped_jobs(self) -> int:
        """Frames no worker was free to swap or enhance (replaced by a newer frame)."""
        pools = (self._pool, self._enhance_pool)
        return sum(pool.dropped_jobs for pool in pools if pool is not None)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Pipeline can only be started once")
        if self._swappers:
            if len(self._swappers) > 1:
                self._presenter = Presenter(self._publish)
                self._presenter.start()
            self._pool = LatestJobPool(
                [self._make_handler(lazy) for lazy in self._swappers], name="swap"
            )
            self._pool.start()
            self._enhance_pool = LatestJobPool([self._handle_enhance], name="enhance")
            self._enhance_pool.start()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                logger.warning("Pipeline thread did not stop within %.1fs", timeout_s)
        if self._pool is not None:
            self._pool.stop(timeout_s)
        if self._enhance_pool is not None:
            self._enhance_pool.stop(timeout_s)
        if self._presenter is not None:
            self._presenter.stop(timeout_s)

    @property
    def presenter_delay_ms(self) -> float:
        return self._presenter.delay_ns / 1e6 if self._presenter is not None else 0.0

    def process(self, frame: CapturedFrame) -> ProcessedFrame | None:
        """Run the per-frame stages (pipeline thread). Returns the result, or None when the frame
        was handed to a swap worker (it publishes the result itself)."""
        settings = self.settings  # read once: consistent for the whole frame
        timings: dict[str, float] = {}
        faces: tuple[TrackedFace, ...] = ()
        status = ""

        if settings.detect_faces and self._detector is not None:
            detector = self._detector.get()
            if detector is not None:
                self._finder.tracker.smoothing = settings.smooth_landmarks
                with timed(timings, "detect"):
                    faces = self._finder.find(detector, frame.image, frame.t_capture_ns / 1e9)
                if settings.swap and self._no_face_for(faces, frame.t_capture_ns):
                    status = NO_FACE_STATUS
            elif (error := self._detector.error) is not None:
                self._report(error)
                status = "Face detector unavailable"
            else:
                status = "Loading face detector…"
        else:
            self._finder.reset()  # stale tracks would match unrelated faces after a pause

        if settings.swap and settings.source is not None and faces and self._swapper is not None:
            swapper = self._swapper.get()
            if swapper is not None:
                latent = self._latent_for(settings.source, swapper)
                crops = self._align(frame, faces, swapper, settings, timings)
                enhancer, status = self._enhancer_for(settings, status)
                job = SwapJob(
                    frame,
                    faces,
                    crops,
                    latent,
                    timings,
                    status,
                    time.perf_counter_ns(),
                    enhancer,
                    settings.enhance_strength,
                    settings.enhance_parallel,
                )
                if self._pool is not None and self._pool.is_running:
                    self._pool.submit(job)
                    return None
                swapped = self._run_job(swapper, job)  # inline (tests, scripts)
                if job.enhancer is None or job.enhance_strength <= 0:
                    return swapped
                return self._run_enhance(EnhanceJob(swapped, job, swapper.crop_size, 0))
            if (error := self._swapper.error) is not None:
                self._report(error)
                status = "Face swapper unavailable"
            else:
                status = "Loading face swapper…"

        return ProcessedFrame(
            seq=frame.seq,
            t_capture_ns=frame.t_capture_ns,
            t_done_ns=time.perf_counter_ns(),
            image=frame.image,
            timings_ms=timings,
            faces=faces,
            status=status,
        )

    @staticmethod
    def _run_job(swapper: Swapper, job: SwapJob) -> ProcessedFrame:
        timings = dict(job.timings_ms)
        timings["queue"] = (time.perf_counter_ns() - job.t_submit_ns) / 1e6
        with timed(timings, "swap"):
            image = job.frame.image.copy()  # never modify the captured frame (Original view, M6)
            for crop, matrix, mask in job.crops:
                paste_back(image, swapper.generate(crop, job.latent), matrix, mask)
        return ProcessedFrame(
            seq=job.frame.seq,
            t_capture_ns=job.frame.t_capture_ns,
            t_done_ns=time.perf_counter_ns(),
            image=image,
            timings_ms=timings,
            faces=job.faces,
            status=job.status,
        )

    def _align(
        self,
        frame: CapturedFrame,
        faces: tuple[TrackedFace, ...],
        swapper: Swapper,
        settings: PipelineSettings,
        timings: dict[str, float],
    ) -> tuple[tuple[Frame, Matrix, FloatArray | None], ...]:
        """Aligned crop, matrix and blend mask per face.

        Face mask: outline from landmarks ("outline"; the oval until the landmarks model is
        ready) or the oval. The mouth mask, when enabled, is cut out of it. None = plain oval
        (paste_back default). Landmarks run only when the outline or the mouth needs them.
        """
        points: list[NDArray[np.float32] | None] = [None] * len(faces)
        if settings.mask_shape == "outline" or settings.mouth_mask:
            points = self._landmarks(frame, faces, settings.smooth_landmarks, timings)
        size = swapper.crop_size
        crops = []
        with timed(timings, "align"):
            for face, pts in zip(faces, points, strict=True):
                crop, matrix = swapper.align(frame.image, face.kps)
                mask: FloatArray | None = None
                if pts is not None and settings.mask_shape == "outline":
                    outline = region_mask(face_outline(pts), matrix, size)
                    mask = np.minimum(outline, forehead_limit(size))  # D37
                if pts is not None and settings.mouth_mask:
                    mouth = mouth_mask(
                        pts,
                        matrix,
                        size,
                        size=settings.mouth_size,
                        feather=settings.mouth_feather,
                    )
                    mask = cut_out(face_mask(size) if mask is None else mask, mouth)
                crops.append((crop, matrix, mask))
        return tuple(crops)

    def _landmarks(
        self,
        frame: CapturedFrame,
        faces: tuple[TrackedFace, ...],
        smooth: bool,
        timings: dict[str, float],
    ) -> list[NDArray[np.float32] | None]:
        """106 landmarks per face (frame coords), smoothed per track; None per face while the
        landmarks model is unavailable (paste-back then uses the oval, no mouth mask)."""
        landmarker = self._landmarker.get() if self._landmarker is not None else None
        if landmarker is None:
            return [None] * len(faces)
        live = {face.track_id for face in faces}
        for track_id in [t for t in self._landmark_filters if t not in live]:
            del self._landmark_filters[track_id]
        result: list[NDArray[np.float32] | None] = []
        t_s = frame.t_capture_ns / 1e9
        with timed(timings, "landmarks"):
            for face in faces:
                points = landmarker.landmarks(frame.image, face.bbox)
                if smooth:
                    flt = self._landmark_filters.setdefault(face.track_id, OneEuroFilter())
                    points = flt(points, t_s, scale=float(face.bbox[2] - face.bbox[0]))
                result.append(points)
        return result

    @staticmethod
    def _run_enhance(task: EnhanceJob) -> ProcessedFrame:
        """Enhance every swapped face in place (the swapped image is private to this job)."""
        swapped, job = task.swapped, task.job
        assert job.enhancer is not None
        timings = dict(swapped.timings_ms)
        if task.t_submit_ns:
            timings["enh wait"] = (time.perf_counter_ns() - task.t_submit_ns) / 1e6
        with timed(timings, "enhance"):
            for face, (_crop, matrix, mask) in zip(job.faces, job.crops, strict=True):
                blend = face_mask(task.crop_size) if mask is None else mask
                enhance_face(
                    job.enhancer,
                    swapped.image,
                    face.kps,
                    blend,
                    matrix,
                    job.enhance_strength,
                )
        return ProcessedFrame(
            seq=swapped.seq,
            t_capture_ns=swapped.t_capture_ns,
            t_done_ns=time.perf_counter_ns(),
            image=swapped.image,
            timings_ms=timings,
            faces=swapped.faces,
            status=swapped.status,
        )

    def _make_handler(self, lazy: LazyModel[Swapper]) -> Callable[[SwapJob], None]:
        primary = self._swapper

        def handle(job: SwapJob) -> None:
            # An extra model that is still loading (or failed) → use the primary one.
            swapper = lazy.get() or (primary.get() if primary is not None else None)
            if swapper is None:
                return
            swapped = self._run_job(swapper, job)
            pool = self._enhance_pool
            if job.enhancer is None or job.enhance_strength <= 0:
                self._deliver(swapped)
            elif job.enhance_parallel and pool is not None:
                pool.submit(EnhanceJob(swapped, job, swapper.crop_size, time.perf_counter_ns()))
            else:  # same compute unit: right after the swap, in this worker
                self._deliver(self._run_enhance(EnhanceJob(swapped, job, swapper.crop_size, 0)))

        return handle

    def _handle_enhance(self, task: EnhanceJob) -> None:
        self._deliver(self._run_enhance(task))

    def _deliver(self, result: ProcessedFrame) -> None:
        if self._presenter is not None:
            self._presenter.add(result)
        else:
            self._publish(result)

    def _publish(self, result: ProcessedFrame) -> None:
        """Thread-safe; keeps output in capture order (drops results older than the last one)."""
        with self._publish_lock:
            if result.seq <= self._last_published:
                self.stale_results += 1
                return
            self._last_published = result.seq
            try:
                self._output.put(result)
            except SlotClosedError:
                return
            self.fps_meter.tick()
        if self._on_result is not None:
            self._on_result(result)

    def _enhancer_for(self, settings: PipelineSettings, status: str) -> tuple[Enhancer | None, str]:
        """The ready enhancer (or None) and the overlay status while it loads / after a failure:
        swapping goes on without enhancement meanwhile."""
        if settings.enhancer is None:
            return None, status
        enhancer = settings.enhancer.get()
        if enhancer is not None:
            return enhancer, status
        if (error := settings.enhancer.error) is not None:
            self._report(error)
            return None, status or "Face enhancer unavailable"
        return None, status or "Loading face enhancer…"

    def _no_face_for(self, faces: tuple[TrackedFace, ...], t_ns: int) -> bool:
        """True once no face was seen for NO_FACE_DELAY_S (short detection gaps don't flash)."""
        if faces or self._last_face_ns is None:
            self._last_face_ns = t_ns
            return False
        return (t_ns - self._last_face_ns) / 1e9 >= NO_FACE_DELAY_S

    def _latent_for(self, source: SourceFace, swapper: Swapper) -> FloatArray:
        if self._latent is None or self._latent[0] is not source:
            self._latent = (source, swapper.source_latent(source.embedding))
        return self._latent[1]

    def _report(self, error: FaceSwapError) -> None:
        if id(error) in self._reported:
            return
        self._reported.add(id(error))
        if self._on_error is not None:
            self._on_error(error)

    def _run(self) -> None:
        last_seq = 0
        while not self._stop.is_set():
            try:
                got = self._input.get_newer(last_seq, timeout=0.1)
            except SlotClosedError:
                break
            if got is None:
                continue
            seq, frame = got
            if last_seq:
                self.dropped_frames += seq - last_seq - 1
            last_seq = seq
            if not self._limiter.accept(frame.t_capture_ns, self.settings.max_fps):
                self.limited_frames += 1
                continue
            try:
                result = self.process(frame)
            except Exception:
                # A bad frame must not kill the thread; log and keep going.
                logger.exception("Error while processing frame %d", frame.seq)
                continue
            if result is not None:
                self._deliver(result)
        logger.info("Pipeline thread stopped")
