from __future__ import annotations

import threading

import pytest

from faceswap.core.perf_probe import SwapTimings, estimate_fps, time_generate
from tests.fakes import FakeSwapper

M3_PRO = SwapTimings(gpu_ms=54.0, ane_ms=120.0)


@pytest.mark.parametrize(
    ("mode", "enhancer", "low", "high"),
    [  # what the full pipeline really did on the M3 Pro (benchmark + live, D45)
        ("low_latency", "off", 16.0, 18.5),
        ("smooth", "off", 21.0, 25.0),
        ("light", "off", 15.0, 15.0),
        ("low_latency", "gpen_bfr_256", 11.5, 14.5),
        ("smooth", "gfpgan_1.4", 4.5, 7.0),
    ],
)
def test_estimates_match_the_m3_pro(mode: str, enhancer: str, low: float, high: float) -> None:
    assert low <= estimate_fps(mode, enhancer, M3_PRO) <= high


def test_slower_mac_gets_lower_estimates() -> None:
    slow = SwapTimings(gpu_ms=90.0, ane_ms=0.0)  # Neural Engine not measured
    assert estimate_fps("low_latency", "off", slow) < estimate_fps("low_latency", "off", M3_PRO)
    # Smooth without a measured Neural Engine never promises more than one GPU worker.
    assert estimate_fps("smooth", "off", slow) <= estimate_fps("low_latency", "off", slow) + 1e-6
    assert estimate_fps("light", "off", slow) < 15.0  # the cap is not a promise


def test_estimate_never_exceeds_the_camera() -> None:
    assert estimate_fps("smooth", "off", SwapTimings(5.0, 5.0)) == 30.0


def test_time_generate_and_cancel() -> None:
    swapper = FakeSwapper()
    ms = time_generate(swapper, runs=4, warmup=1)
    assert ms is not None and ms >= 0.0
    assert swapper.generated == 5
    cancel = threading.Event()
    cancel.set()
    assert time_generate(FakeSwapper(), cancel=cancel) is None
