"""A live session = camera capture thread + processing thread wired by latest-frame slots.

This is the only object the UI drives: start(), stop(), update_settings(), latest_result(),
stats(). Models (e.g. the detector) are shared across sessions and passed in.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from faceswap.core.capture import (
    CameraCapture,
    CapturedFrame,
    CaptureFormat,
    VideoSourceFactory,
    open_avfoundation,
)
from faceswap.core.detector import Detector
from faceswap.core.errors import FaceSwapError
from faceswap.core.frame_slot import LatestSlot
from faceswap.core.landmarks import Landmarker
from faceswap.core.models import LazyModel
from faceswap.core.pipeline import Pipeline, PipelineSettings, ProcessedFrame
from faceswap.core.swapper import Swapper

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionStats:
    capture_fps: float
    process_fps: float
    dropped_frames: int
    capture_format: CaptureFormat | None
    dropped_jobs: int = 0  # detected frames no swap worker was free for


class LiveSession:
    """Single-use: create a new session for each Start.

    Callbacks are invoked from worker threads — the UI must marshal them to its own thread.
    """

    def __init__(
        self,
        camera_index: int,
        *,
        width: int = 1280,
        height: int = 720,
        on_result: Callable[[ProcessedFrame], None] | None = None,
        on_error: Callable[[FaceSwapError], None] | None = None,
        on_started: Callable[[CaptureFormat], None] | None = None,
        source_factory: VideoSourceFactory = open_avfoundation,
        detector: LazyModel[Detector] | None = None,
        landmarker: LazyModel[Landmarker] | None = None,
        swapper: LazyModel[Swapper] | None = None,
        extra_swappers: Sequence[LazyModel[Swapper]] = (),
        settings: PipelineSettings | None = None,
    ) -> None:
        self._frames: LatestSlot[CapturedFrame] = LatestSlot()
        self._results: LatestSlot[ProcessedFrame] = LatestSlot()
        self.capture = CameraCapture(
            camera_index,
            self._frames,
            width=width,
            height=height,
            source_factory=source_factory,
            on_started=on_started,
            on_error=on_error,
        )
        self.pipeline = Pipeline(
            self._frames,
            self._results,
            on_result=on_result,
            detector=detector,
            landmarker=landmarker,
            swapper=swapper,
            extra_swappers=extra_swappers,
            settings=settings,
            on_error=on_error,
        )
        self._started = False

    def start(self) -> None:
        self._started = True
        self.pipeline.start()
        self.capture.start()

    def stop(self) -> None:
        """Stop and join both threads. Safe to call more than once."""
        if not self._started:
            return
        self.capture.stop()
        self._frames.close()  # wakes the pipeline if it is waiting
        self.pipeline.stop()
        self._results.close()
        self._started = False

    def update_settings(self, settings: PipelineSettings) -> None:
        """Applies from the next processed frame (atomic reference swap)."""
        self.pipeline.settings = settings

    def latest_result(self) -> ProcessedFrame | None:
        got = self._results.latest()
        return None if got is None else got[1]

    def stats(self) -> SessionStats:
        return SessionStats(
            capture_fps=self.capture.fps_meter.fps,
            process_fps=self.pipeline.fps_meter.fps,
            dropped_frames=self.pipeline.dropped_frames,
            capture_format=self.capture.format,
            dropped_jobs=self.pipeline.dropped_jobs,
        )
