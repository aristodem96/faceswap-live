"""Marshals core callbacks (worker threads) onto the Qt main thread via queued signals."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal

from faceswap.core.pipeline import ProcessedFrame


class CoreBridge(QObject):
    """Lives in the main thread. Signals emitted from worker threads are delivered queued.

    `result_ready` is coalesced: at most one is pending at a time, so the UI never builds a
    backlog of repaints. The UI calls `ack_result()` and then reads the newest result itself.
    """

    result_ready = Signal()
    session_started = Signal(int, str)  # session id, human-readable format
    session_error = Signal(int, str, bool)  # session id, message, is camera error (fatal)
    cameras_found = Signal(object)  # list[CameraDevice]
    source_loaded = Signal(int, object)  # request id, SourceFace
    source_failed = Signal(int, str)  # request id, message
    sources_done = Signal(int)  # request id: the whole batch was processed
    model_failed = Signal(str, str)  # model name, message
    perf_measured = Signal(str, float, float)  # swap model id, GPU ms, Neural Engine ms (D45)
    voice_test_done = Signal(str)  # "" = played, else the error message (M14)
    voice_test_recording = Signal()  # the Test recording started: "Speak…" (M15)
    ai_voice_ready = Signal(int, object, str)  # request id, RvcEffect or None, error (M15)
    ai_voice_progress = Signal(int, object)  # request id, core.ai_voice.LoadProgress
    voice_added = Signal(object, str)  # VoiceInfo or None, error (M15)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pending = threading.Event()

    def notify_result(self, _result: ProcessedFrame) -> None:
        """Called from the pipeline thread for every processed frame."""
        if not self._pending.is_set():
            self._pending.set()
            self.result_ready.emit()

    def ack_result(self) -> None:
        """Called from the UI thread before reading the newest result."""
        self._pending.clear()
