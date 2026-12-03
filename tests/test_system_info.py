from __future__ import annotations

import subprocess

import pytest

from faceswap.core.model_hub import DEFAULT_MODE, recommended_mode
from faceswap.core.system_info import (
    TIER_BASE,
    TIER_MAX,
    TIER_PRO,
    TIER_UNKNOWN,
    MacInfo,
    Requirement,
    chip_tier,
    read_mac_info,
)

AIR_M4 = MacInfo("Apple M4", 16, TIER_BASE)
M3_PRO = MacInfo("Apple M3 Pro", 18, TIER_PRO)
UNKNOWN = MacInfo("", 0, TIER_UNKNOWN)


@pytest.mark.parametrize(
    ("chip", "tier"),
    [
        ("Apple M1", TIER_BASE),
        ("Apple M4", TIER_BASE),
        ("Apple M3 Pro", TIER_PRO),
        ("Apple M2 Max", TIER_MAX),
        ("Apple M1 Ultra", TIER_MAX),
        ("Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz", TIER_UNKNOWN),
        ("", TIER_UNKNOWN),
    ],
)
def test_chip_tier(chip: str, tier: int) -> None:
    assert chip_tier(chip) == tier


def test_read_mac_info_from_sysctl() -> None:
    values = {"machdep.cpu.brand_string": "Apple M4", "hw.memsize": str(16 * 2**30)}
    info = read_mac_info(values.__getitem__)
    assert info == AIR_M4
    assert info.summary == "Apple M4 · 16 GB"


def test_read_mac_info_never_raises() -> None:
    def broken(_name: str) -> str:
        raise subprocess.CalledProcessError(1, "sysctl")

    assert read_mac_info(broken) == UNKNOWN


def test_requirement_fits() -> None:
    pro = Requirement(TIER_PRO, 16, "M Pro+ · 16 GB")
    assert pro.fits(M3_PRO) is True
    assert pro.fits(AIR_M4) is False
    assert pro.fits(MacInfo("Apple M4 Pro", 8, TIER_PRO)) is False  # not enough memory
    assert pro.fits(UNKNOWN) is None  # no warnings on an unknown Mac
    assert "may be slow" in pro.tooltip(AIR_M4)
    assert "should run well" in pro.tooltip(M3_PRO)


def test_recommended_mode() -> None:
    assert recommended_mode(AIR_M4) == "light"
    assert recommended_mode(M3_PRO) == DEFAULT_MODE
    assert recommended_mode(UNKNOWN) == DEFAULT_MODE
