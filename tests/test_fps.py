from __future__ import annotations

import pytest

from faceswap.utils.fps import FpsMeter, timed


class FakeClock:
    def __init__(self) -> None:
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += int(ms * 1e6)


def test_fps_steady_30() -> None:
    clock = FakeClock()
    meter = FpsMeter(window_s=1.0, clock=clock)
    for _ in range(60):
        meter.tick()
        clock.advance_ms(1000 / 30)
    assert meter.fps == pytest.approx(30, rel=0.02)


def test_fps_needs_two_ticks() -> None:
    clock = FakeClock()
    meter = FpsMeter(clock=clock)
    assert meter.fps == 0.0
    meter.tick()
    assert meter.fps == 0.0


def test_fps_drops_to_zero_after_window_without_ticks() -> None:
    clock = FakeClock()
    meter = FpsMeter(window_s=1.0, clock=clock)
    for _ in range(10):
        meter.tick()
        clock.advance_ms(10)
    clock.advance_ms(2000)
    assert meter.fps == 0.0


def test_reset() -> None:
    clock = FakeClock()
    meter = FpsMeter(clock=clock)
    meter.tick()
    clock.advance_ms(10)
    meter.tick()
    meter.reset()
    assert meter.fps == 0.0


def test_timed_records_ms_even_on_exception() -> None:
    clock = FakeClock()
    timings: dict[str, float] = {}
    with timed(timings, "detect", clock=clock):
        clock.advance_ms(12.5)
    assert timings == {"detect": pytest.approx(12.5)}
    with pytest.raises(ValueError), timed(timings, "swap", clock=clock):
        clock.advance_ms(3)
        raise ValueError
    assert timings["swap"] == pytest.approx(3)
