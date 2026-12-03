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


def test_frame_limiter_takes_every_second_frame_of_30fps() -> None:
    from faceswap.utils.fps import FrameLimiter

    limiter = FrameLimiter()
    step = 1_000_000_000 // 30
    jitter = [0, 2, -3, 1, 4, -2] * 10  # ms-level camera timestamp jitter
    accepted = [
        i for i in range(60) if limiter.accept(i * step + jitter[i] * 1_000_000, max_fps=15.0)
    ]
    assert accepted == list(range(0, 60, 2))


def test_frame_limiter_off_and_restart_after_pause() -> None:
    from faceswap.utils.fps import FrameLimiter

    limiter = FrameLimiter()
    assert all(limiter.accept(i, max_fps=0.0) for i in range(10))
    assert limiter.accept(0, 15.0)
    assert not limiter.accept(33_000_000, 15.0)
    assert limiter.accept(5_000_000_000, 15.0)  # after a pause: no burst of catch-up frames
    assert not limiter.accept(5_033_000_000, 15.0)
    assert limiter.accept(5_066_000_000, 15.0)
