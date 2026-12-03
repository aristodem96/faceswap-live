from __future__ import annotations

import threading
import time

import pytest

from faceswap.core.frame_slot import LatestSlot, SlotClosedError


def test_empty_slot() -> None:
    slot: LatestSlot[str] = LatestSlot()
    assert slot.seq == 0
    assert slot.latest() is None
    assert slot.get_newer(0, timeout=0.01) is None


def test_put_overwrites_and_increments_seq() -> None:
    slot: LatestSlot[str] = LatestSlot()
    assert slot.put("a") == 1
    assert slot.put("b") == 2
    assert slot.latest() == (2, "b")
    assert slot.get_newer(0, timeout=0) == (2, "b")  # "a" was dropped
    assert slot.get_newer(2, timeout=0.01) is None


def test_get_newer_wakes_on_put_from_other_thread() -> None:
    slot: LatestSlot[int] = LatestSlot()
    threading.Timer(0.05, lambda: slot.put(42)).start()
    t0 = time.monotonic()
    assert slot.get_newer(0, timeout=2.0) == (1, 42)
    assert time.monotonic() - t0 < 1.0


def test_close_wakes_waiter_with_error() -> None:
    slot: LatestSlot[int] = LatestSlot()
    threading.Timer(0.05, slot.close).start()
    with pytest.raises(SlotClosedError):
        slot.get_newer(0, timeout=2.0)
    with pytest.raises(SlotClosedError):
        slot.put(1)


def test_closed_slot_still_returns_unseen_item() -> None:
    slot: LatestSlot[int] = LatestSlot()
    slot.put(7)
    slot.close()
    assert slot.get_newer(0) == (1, 7)
    with pytest.raises(SlotClosedError):
        slot.get_newer(1)


def test_slow_consumer_only_sees_newest() -> None:
    slot: LatestSlot[int] = LatestSlot()
    for i in range(1000):
        slot.put(i)
    assert slot.get_newer(0, timeout=0) == (1000, 999)
