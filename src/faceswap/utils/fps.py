"""FPS measurement and per-stage timing helpers. Thread-safe where noted."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, MutableMapping
from contextlib import contextmanager

Clock = Callable[[], int]  # returns nanoseconds, monotonic


class FpsMeter:
    """Rolling FPS over the last `window_s` seconds. `tick()` and `fps` may be called from
    different threads."""

    def __init__(self, window_s: float = 1.0, clock: Clock = time.perf_counter_ns) -> None:
        self._window_ns = int(window_s * 1e9)
        self._clock = clock
        self._ticks: deque[int] = deque()
        self._lock = threading.Lock()

    def tick(self) -> None:
        now = self._clock()
        with self._lock:
            self._ticks.append(now)
            self._prune(now)

    @property
    def fps(self) -> float:
        now = self._clock()
        with self._lock:
            self._prune(now)
            n = len(self._ticks)
            if n < 2:
                return 0.0
            span_ns = self._ticks[-1] - self._ticks[0]
            # Average interval between ticks; stays meaningful when the window is half-filled.
            return (n - 1) * 1e9 / span_ns if span_ns > 0 else 0.0

    def reset(self) -> None:
        with self._lock:
            self._ticks.clear()

    def _prune(self, now: int) -> None:
        cutoff = now - self._window_ns
        while self._ticks and self._ticks[0] < cutoff:
            self._ticks.popleft()


@contextmanager
def timed(
    timings_ms: MutableMapping[str, float], stage: str, clock: Clock = time.perf_counter_ns
) -> Iterator[None]:
    """Measure the block and store its duration in milliseconds under `stage`."""
    start = clock()
    try:
        yield
    finally:
        timings_ms[stage] = (clock() - start) / 1e6
