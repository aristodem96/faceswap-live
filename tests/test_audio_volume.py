from __future__ import annotations

from faceswap.core.audio_volume import _fourcc, ensure_full_output_volume, output_volumes


def test_fourcc() -> None:
    assert _fourcc("volm") == 0x766F6C6D


def test_unknown_device_is_left_alone() -> None:
    assert output_volumes("No Such Device 9f3c") == {}
    assert ensure_full_output_volume("No Such Device 9f3c") is False
