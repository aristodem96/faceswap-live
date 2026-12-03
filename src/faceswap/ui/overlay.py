"""Overlay text formatting (pure function, no Qt — unit-tested)."""

from __future__ import annotations

from collections.abc import Mapping

from faceswap.core.session import SessionStats


def format_overlay(
    stats: SessionStats,
    display_fps: float,
    latency_ms: float,
    timings_ms: Mapping[str, float],
) -> list[str]:
    fmt = stats.capture_format
    size = f"{fmt.width}x{fmt.height}" if fmt else "?"
    lines = [
        f"Camera   {stats.capture_fps:5.1f} fps  {size}",
        f"Process  {stats.process_fps:5.1f} fps  dropped {stats.dropped_frames}",
        f"Display  {display_fps:5.1f} fps",
        f"Latency  {latency_ms:5.1f} ms  capture->display",
    ]
    lines += [f"  {stage:<8}{ms:6.1f} ms" for stage, ms in timings_ms.items()]
    return lines
