"""Which Mac the app runs on, and rough hardware requirements of modes and models (DECISIONS D44).

The requirement numbers are estimates: everything was measured on an M3 Pro (swap 54 ms on the
GPU, 120 ms on the Neural Engine). Base chips (M1-M4 without Pro/Max) have about half the GPU
cores, so they are expected to run ~25-40 % slower; MacBook Airs have no fan and slow down further
under a long load.
"""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)

# Chip tiers, ordered: a requirement of TIER_PRO is met by Pro, Max and Ultra chips.
TIER_UNKNOWN = 0  # Intel Mac or detection failed: no warnings are shown
TIER_BASE = 1  # M1, M2, M3, M4… (MacBook Air, 13"/14" base MacBook Pro, iMac, Mac mini)
TIER_PRO = 2
TIER_MAX = 3  # Max and Ultra
TIER_NAMES = {TIER_BASE: "M1+", TIER_PRO: "M Pro+", TIER_MAX: "M Max+"}

_APPLE_CHIP = re.compile(r"^Apple M\d+(?: (Pro|Max|Ultra))?\b")


@dataclass(frozen=True, slots=True)
class MacInfo:
    chip: str  # "Apple M4", "Apple M3 Pro", "" when unknown
    memory_gb: int  # 0 when unknown
    tier: int

    @property
    def summary(self) -> str:
        if not self.chip:
            return "unknown Mac"
        return f"{self.chip} · {self.memory_gb} GB" if self.memory_gb else self.chip


@dataclass(frozen=True, slots=True)
class Requirement:
    """Rough minimum for a mode or model, shown next to it in the UI."""

    min_tier: int
    min_memory_gb: int
    short: str  # e.g. "M1+ · 8 GB · ~11-17 fps"
    detail: str = ""  # one more sentence for the tooltip

    def fits(self, mac: MacInfo) -> bool | None:
        """True/False for a known Apple Silicon Mac, None when the Mac is unknown."""
        if mac.tier == TIER_UNKNOWN:
            return None
        memory_ok = mac.memory_gb == 0 or mac.memory_gb >= self.min_memory_gb
        return mac.tier >= self.min_tier and memory_ok

    def tooltip(self, mac: MacInfo) -> str:
        lines = [f"Needs about: {self.short}"]
        if self.detail:
            lines.append(self.detail)
        fits = self.fits(mac)
        if fits is not None:
            verdict = "should run well" if fits else "may be slow on this Mac"
            lines.append(f"This Mac: {mac.summary}: {verdict}.")
        lines.append("Estimates from an M3 Pro; base chips and fanless Airs are slower.")
        return "\n".join(lines)


def chip_tier(chip: str) -> int:
    match = _APPLE_CHIP.match(chip.strip())
    if match is None:
        return TIER_UNKNOWN
    variant = match.group(1)
    if variant in ("Max", "Ultra"):
        return TIER_MAX
    return TIER_PRO if variant == "Pro" else TIER_BASE


def _sysctl(name: str) -> str:
    result = subprocess.run(
        ["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=2, check=True
    )
    return result.stdout.strip()


def read_mac_info(sysctl: Callable[[str], str] = _sysctl) -> MacInfo:
    """Chip name and memory from sysctl; never raises (unknown → TIER_UNKNOWN)."""
    try:
        chip = sysctl("machdep.cpu.brand_string")
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Cannot read the chip name: %s", exc)
        return MacInfo("", 0, TIER_UNKNOWN)
    try:
        memory_gb = round(int(sysctl("hw.memsize")) / 2**30)
    except (OSError, subprocess.SubprocessError, ValueError):
        memory_gb = 0
    return MacInfo(chip, memory_gb, chip_tier(chip))


@lru_cache(maxsize=1)
def mac_info() -> MacInfo:
    info = read_mac_info()
    logger.info("Running on %s", info.summary)
    return info


ANY_APPLE_SILICON = Requirement(TIER_BASE, 8, "M1+ · 8 GB")
