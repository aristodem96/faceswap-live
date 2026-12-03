"""Single-item "latest value" handoff between threads (see DECISIONS D3).

The producer overwrites the slot; the consumer waits for an item newer than the one it has seen.
Stale items are silently dropped, so memory and latency stay bounded no matter how slow the
consumer is.
"""

from __future__ import annotations

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class SlotClosedError(Exception):
    """Raised to waiting consumers after `close()` once nothing newer is left."""


class LatestSlot(Generic[T]):
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item: T | None = None
        self._seq = 0
        self._closed = False

    @property
    def seq(self) -> int:
        """Sequence number of the newest item (0 = nothing published yet)."""
        with self._cond:
            return self._seq

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def put(self, item: T) -> int:
        """Publish `item`, replacing any previous one. Returns its sequence number."""
        with self._cond:
            if self._closed:
                raise SlotClosedError("put() on a closed slot")
            self._seq += 1
            self._item = item
            self._cond.notify_all()
            return self._seq

    def latest(self) -> tuple[int, T] | None:
        """Non-blocking: the newest (seq, item), or None if nothing was published."""
        with self._cond:
            if self._item is None:
                return None
            return self._seq, self._item

    def get_newer(self, after_seq: int, timeout: float | None = None) -> tuple[int, T] | None:
        """Block until an item with seq > `after_seq` exists and return it.

        Returns None on timeout. Raises SlotClosedError if the slot is closed and there is
        nothing newer to return.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._closed or self._seq > after_seq, timeout)
            if self._seq > after_seq and self._item is not None:
                return self._seq, self._item
            if self._closed:
                raise SlotClosedError("slot closed")
            return None

    def close(self) -> None:
        """Wake all waiters; further `put()` calls raise. Idempotent."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
