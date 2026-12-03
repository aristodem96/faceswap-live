"""Overlay text formatting (pure function, no Qt — unit-tested)."""

from __future__ import annotations

from faceswap.core.pipeline import ProcessedFrame
from faceswap.core.session import SessionStats


def format_overlay(
    stats: SessionStats,
    display_fps: float,
    latency_ms: float,
    result: ProcessedFrame,
) -> list[str]:
    fmt = stats.capture_format
    size = f"{fmt.width}x{fmt.height}" if fmt else "?"
    dropped = stats.dropped_frames + stats.dropped_jobs
    lines = [
        f"Camera   {stats.capture_fps:5.1f} fps  {size}",
        f"Process  {stats.process_fps:5.1f} fps  dropped {dropped}",
        f"Display  {display_fps:5.1f} fps",
        f"Latency  {latency_ms:5.1f} ms  capture->display",
    ]
    lines += [f"  {stage:<8}{ms:6.1f} ms" for stage, ms in result.timings_ms.items()]
    if "detect" in result.timings_ms:
        lines.append(f"Faces    {len(result.faces)}")
    if result.status:
        lines.append(result.status)
    return lines
