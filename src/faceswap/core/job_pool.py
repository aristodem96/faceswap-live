"""A small pool of worker threads that always work on the NEWEST job (DECISIONS D24).

Used for face generation: the pipeline thread detects/aligns frame N+1 while a worker generates
frame N. There is one pending-job slot: submitting replaces a job no worker has taken yet (it is
counted as dropped), so nothing ever queues up and latency stays bounded. Each worker has its own
handler (e.g. bound to its own model session / compute unit).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)

J = TypeVar("J")


class LatestJobPool(Generic[J]):
    def __init__(self, handlers: Sequence[Callable[[J], None]], name: str = "worker") -> None:
        if not handlers:
            raise ValueError("LatestJobPool needs at least one handler")
        self._handlers = list(handlers)
        self._name = name
        self._cond = threading.Condition()
        self._pending: J | None = None
        self._stopped = False
        self._threads: list[threading.Thread] = []
        self.dropped_jobs = 0  # submitted jobs replaced before any worker took them

    @property
    def size(self) -> int:
        return len(self._handlers)

    @property
    def is_running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def start(self) -> None:
        if self._threads:
            raise RuntimeError("LatestJobPool can only be started once")
        for i, handler in enumerate(self._handlers):
            thread = threading.Thread(
                target=self._run, args=(handler,), name=f"{self._name}-{i}", daemon=True
            )
            self._threads.append(thread)
            thread.start()

    def submit(self, job: J) -> None:
        """Never blocks. Ignored after stop()."""
        with self._cond:
            if self._stopped:
                return
            if self._pending is not None:
                self.dropped_jobs += 1
            self._pending = job
            self._cond.notify()

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._cond:
            self._stopped = True
            self._pending = None
            self._cond.notify_all()
        deadline = time.monotonic() + timeout_s
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(max(deadline - time.monotonic(), 0.0))
                if thread.is_alive():
                    logger.warning("%s did not stop within %.1fs", thread.name, timeout_s)

    def _take(self) -> J | None:
        with self._cond:
            while self._pending is None and not self._stopped:
                self._cond.wait()
            job, self._pending = self._pending, None
            return job

    def _run(self, handler: Callable[[J], None]) -> None:
        while (job := self._take()) is not None:
            try:
                handler(job)
            except Exception:
                logger.exception("%s job failed", threading.current_thread().name)
                time.sleep(0.05)  # don't flood the log if every job fails
