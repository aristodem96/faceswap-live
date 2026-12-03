from __future__ import annotations

import threading

import pytest

from faceswap.core.perf_probe import SwapTimings, estimate_fps, time_generate
from tests.fakes import FakeSwapper

M3_PRO = SwapTimings(gpu_ms=54.0, ane_ms=120.0)  # inswapper FP16
INS = "inswapper_128_fp16"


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
    assert low <= estimate_fps(mode, enhancer, M3_PRO, INS) <= high


def test_slower_mac_gets_lower_estimates() -> None:
    slow = SwapTimings(gpu_ms=90.0, ane_ms=0.0)  # Neural Engine not measured
    assert estimate_fps("low_latency", "off", slow) < estimate_fps(
        "low_latency", "off", M3_PRO, INS
    )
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


HYPERSWAP_M3_PRO = SwapTimings(gpu_ms=40.7, ane_ms=60.8)


@pytest.mark.parametrize(
    ("mode", "occlusion", "parsing", "low", "high"),
    [  # scripts/benchmark.py on the M3 Pro with HyperSwap (D48)
        ("low_latency", False, False, 17.5, 20.0),
        ("smooth", False, False, 26.0, 30.0),
        ("low_latency", True, False, 16.5, 19.0),
        ("low_latency", False, True, 14.5, 17.5),
        ("low_latency", True, True, 12.0, 14.5),
        ("smooth", True, True, 12.0, 19.0),  # conservative: measured 18.7
    ],
)
def test_hyperswap_and_mask_estimates_match_the_m3_pro(
    mode: str, occlusion: bool, parsing: bool, low: float, high: float
) -> None:
    fps = estimate_fps(
        mode, "off", HYPERSWAP_M3_PRO, "hyperswap_1a_256", occlusion=occlusion, parsing=parsing
    )
    assert low <= fps <= high


def test_mac_speed_is_relative_to_the_same_model() -> None:
    # HyperSwap's 61 ms on the ANE is the M3 Pro's normal speed for it, not a 2x faster ANE:
    # the GPEN estimate stays the same as with inswapper.
    with_hyperswap = estimate_fps(
        "low_latency", "gpen_bfr_256", HYPERSWAP_M3_PRO, "hyperswap_1a_256"
    )
    assert with_hyperswap == pytest.approx(
        estimate_fps("low_latency", "gpen_bfr_256", M3_PRO, INS), abs=1.5
    )
    # Parsing and GPEN share the Neural Engine.
    both = estimate_fps("low_latency", "gpen_bfr_256", M3_PRO, INS, parsing=True)
    assert both < estimate_fps("low_latency", "gpen_bfr_256", M3_PRO, INS) - 3
