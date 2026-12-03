"""Processing thread: takes the newest captured frame, runs enabled stages, publishes the result.

M1: passthrough (no stages yet). Detection / swap / mouth mask / enhancement plug in here.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from faceswap.core.capture import CapturedFrame, Frame
from faceswap.core.frame_slot import LatestSlot, SlotClosedError
from faceswap.utils.fps import FpsMeter

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProcessedFrame:
    seq: int  # seq of the source CapturedFrame
    t_capture_ns: int
    t_done_ns: int  # time.perf_counter_ns() when processing finished
    image: Frame  # BGR, same size as the captured frame
    timings_ms: dict[str, float] = field(default_factory=dict)


class Pipeline:
    def __init__(
        self,
        input_slot: LatestSlot[CapturedFrame],
        output_slot: LatestSlot[ProcessedFrame],
        on_result: Callable[[ProcessedFrame], None] | None = None,
    ) -> None:
        self._input = input_slot
        self._output = output_slot
        self._on_result = on_result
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
        """Run all stages on one frame. Pure function of the frame + config: unit-testable."""
        timings: dict[str, float] = {}
        image = frame.image  # passthrough until M2
        return ProcessedFrame(
            seq=frame.seq,
            t_capture_ns=frame.t_capture_ns,
            t_done_ns=time.perf_counter_ns(),
            image=image,
            timings_ms=timings,
        )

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
