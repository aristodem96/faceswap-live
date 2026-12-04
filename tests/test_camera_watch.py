"""Slow-camera watch (D60): fires once, only after the camera stayed slow for a while."""

from __future__ import annotations

from faceswap.core.camera_watch import SlowCameraWatch


def test_fires_once_after_a_sustained_slow_camera() -> None:
    watch = SlowCameraWatch(hold_s=8.0)
    assert not watch.update(15.0, 30.0, 0.0)
    assert not watch.update(15.0, 30.0, 7.0)
    assert watch.update(15.0, 30.0, 8.5)  # 8 s slow → show the hint
    assert not watch.update(15.0, 30.0, 20.0)  # only once


def test_short_dips_and_slow_formats_dont_count() -> None:
    watch = SlowCameraWatch(hold_s=8.0)
    watch.update(15.0, 30.0, 0.0)
    watch.update(29.0, 30.0, 5.0)  # exposure adapted: back to normal, timer restarts
    assert not watch.update(15.0, 30.0, 9.0)
    assert not watch.update(15.0, 30.0, 16.0)
    assert watch.update(15.0, 30.0, 17.5)
    other = SlowCameraWatch(hold_s=1.0)
    for t in range(5):  # a camera that only offers 15 fps is not "too dark"
        assert not other.update(15.0, 15.0, float(t))
    assert not other.update(0.0, 30.0, 10.0)  # no frames yet
