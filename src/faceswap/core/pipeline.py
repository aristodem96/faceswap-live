"""Processing thread: takes the newest captured frame, runs enabled stages, publishes the result.

Stages: detect (M2) → swap (M3). Mouth mask / enhancement plug in here later.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from faceswap.config import AppConfig
from faceswap.core.capture import CapturedFrame, Frame
from faceswap.core.detector import DetectedFace, Detector
from faceswap.core.errors import FaceSwapError
from faceswap.core.frame_slot import LatestSlot, SlotClosedError
from faceswap.core.models import LazyModel
from faceswap.core.source_faces import SourceFace
from faceswap.core.swapper import FloatArray, Swapper
from faceswap.utils.fps import FpsMeter, timed

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineSettings:
    """Immutable; the UI replaces the whole object (atomic reference swap, no locks needed)."""

    detect_faces: bool = True
    swap: bool = False
    source: SourceFace | None = None


def pipeline_settings(
    config: AppConfig,
    source: SourceFace | None,
    *,
    detector_available: bool = True,
    swapper_available: bool = True,
) -> PipelineSettings:
    """Derive which stages run from user-facing settings.

    Detection is not a user switch: it runs only when something consumes faces — the debug
    face view or the swap (DECISIONS D17).
    """
    swap = config.swap_enabled and source is not None and swapper_available and detector_available
    detect = (config.show_face_boxes or swap) and detector_available
    return PipelineSettings(detect_faces=detect, swap=swap, source=source)


@dataclass(frozen=True, slots=True)
class ProcessedFrame:
    seq: int  # seq of the source CapturedFrame
    t_capture_ns: int
    t_done_ns: int  # time.perf_counter_ns() when processing finished
    image: Frame  # BGR, same size as the captured frame
    timings_ms: dict[str, float] = field(default_factory=dict)
    faces: tuple[DetectedFace, ...] = ()  # in `image` pixel coordinates
    status: str = ""  # short human-readable note for the overlay ("Loading face detector…")


class Pipeline:
    def __init__(
        self,
        input_slot: LatestSlot[CapturedFrame],
        output_slot: LatestSlot[ProcessedFrame],
        on_result: Callable[[ProcessedFrame], None] | None = None,
        *,
        detector: LazyModel[Detector] | None = None,
        swapper: LazyModel[Swapper] | None = None,
        settings: PipelineSettings | None = None,
        on_error: Callable[[FaceSwapError], None] | None = None,
    ) -> None:
        self._input = input_slot
        self._output = output_slot
        self._on_result = on_result
        self._on_error = on_error
        self._detector = detector
        self._swapper = swapper
        # Latent for the current source, computed once per source (identity-keyed).
        self._latent: tuple[SourceFace, FloatArray] | None = None
        self.settings = settings or PipelineSettings()
        self._reported: set[int] = set()  # ids of errors already reported (report once)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fps_meter = FpsMeter()
        self.dropped_frames = 0  # captured frames skipped because processing was busy

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Pipeline can only be started once")
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                logger.warning("Pipeline thread did not stop within %.1fs", timeout_s)

    def process(self, frame: CapturedFrame) -> ProcessedFrame:
        """Run all enabled stages on one frame (called from the pipeline thread)."""
        settings = self.settings  # read once: consistent for the whole frame
        timings: dict[str, float] = {}
        faces: tuple[DetectedFace, ...] = ()
        status = ""
        image = frame.image

        if settings.detect_faces and self._detector is not None:
            detector = self._detector.get()
            if detector is not None:
                with timed(timings, "detect"):
                    faces = tuple(detector.detect(image))
            elif (error := self._detector.error) is not None:
                self._report(error)
                status = "Face detector unavailable"
            else:
                status = "Loading face detector…"

        if settings.swap and settings.source is not None and faces and self._swapper is not None:
            swapper = self._swapper.get()
            if swapper is not None:
                with timed(timings, "swap"):
                    latent = self._latent_for(settings.source, swapper)
                    image = image.copy()  # never modify the captured frame (Original view, M6)
                    for face in faces:
                        swapper.swap(image, face.kps, latent)
            elif (error := self._swapper.error) is not None:
                self._report(error)
                status = "Face swapper unavailable"
            else:
                status = "Loading face swapper…"

        return ProcessedFrame(
            seq=frame.seq,
            t_capture_ns=frame.t_capture_ns,
            t_done_ns=time.perf_counter_ns(),
            image=image,
            timings_ms=timings,
            faces=faces,
            status=status,
        )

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
            try:
                result = self.process(frame)
                self._output.put(result)
            except SlotClosedError:
                break
            except Exception:
                # A bad frame must not kill the thread; log and keep going.
                logger.exception("Error while processing frame %d", frame.seq)
                continue
            self.fps_meter.tick()
            if self._on_result is not None:
                self._on_result(result)
        logger.info("Pipeline thread stopped")
