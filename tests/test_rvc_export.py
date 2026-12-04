"""RVC .pth → ONNX on a tiny random model with the real architecture (needs PyTorch, ~5 s)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from faceswap.core.rvc_export import (
    VoiceImportError,
    checkpoint_info,
    export_voice,
    export_voice_isolated,
)

torch = pytest.importorskip("torch")

# RVC v2 40 kHz layout, narrowed (inter/hidden/filter channels) to keep the test fast.
TINY_CONFIG = [1025, 32, 16, 16, 32, 2, 2, 3, 0, "1", [3], [[1, 3, 5]], [10, 10, 2, 2], 32,
               [16, 16, 4, 4], 1, 16, 40000]  # fmt: skip


def tiny_checkpoint(path: Path, **overrides: Any) -> Path:
    from faceswap.third_party.rvc.models_onnx import SynthesizerTrnMsNSFsidM

    net = SynthesizerTrnMsNSFsidM(*TINY_CONFIG, is_half=False, version="v2")
    weights = {k: v.half() for k, v in net.state_dict().items() if not k.startswith("enc_q.")}
    checkpoint = {"weight": weights, "config": TINY_CONFIG, "info": "1epoch", "sr": "40k",
                  "f0": 1, "version": "v2", **overrides}  # fmt: skip
    torch.save(checkpoint, path)
    return path


def run(session: Any, frames: int, skip: int) -> np.ndarray:
    return np.asarray(
        session.run(
            None,
            {
                "phone": np.random.rand(1, frames, 768).astype(np.float32),
                "phone_lengths": np.array([frames], np.int64),
                "pitch": np.random.randint(5, 255, (1, frames)).astype(np.int64),
                "pitchf": (np.random.rand(1, frames) * 300).astype(np.float32),
                "ds": np.array([0], np.int64),
                "rnd": np.random.randn(1, 16, frames).astype(np.float32),  # inter_channels
                "skip_head": np.array([skip], np.int64),
            },
        )[0]
    )


def test_export_keeps_the_length_dynamic_and_synthesizes_from_skip_head(tmp_path: Path) -> None:
    import onnxruntime as ort

    info = export_voice(tiny_checkpoint(tmp_path / "v.pth"), tmp_path / "v.onnx")
    assert (info.sample_rate, info.version, info.epochs) == (40000, "v2", "1epoch")
    session = ort.InferenceSession(str(tmp_path / "v.onnx"), providers=["CPUExecutionProvider"])
    # Lengths other than the export length (300) work: the attention fix (D54).
    for frames, skip in ((281, 249), (120, 0), (64, 60)):
        out = run(session, frames, skip)
        assert out.shape == (1, 1, (frames - skip) * 400) and np.isfinite(out).all()


def test_checkpoint_checks(tmp_path: Path) -> None:
    with pytest.raises(VoiceImportError, match="v2"):
        checkpoint_info({"version": "v1", "config": TINY_CONFIG, "weight": {}})
    with pytest.raises(VoiceImportError, match="without pitch"):
        checkpoint_info({"version": "v2", "f0": 0, "config": TINY_CONFIG, "weight": {}})
    junk = tmp_path / "junk.pth"
    junk.write_bytes(b"not a torch file")
    with pytest.raises(VoiceImportError, match="not an RVC voice model"):
        export_voice(junk, tmp_path / "o.onnx")
    torch.save({"model": {}}, tmp_path / "other.pth")
    with pytest.raises(VoiceImportError, match="not an RVC voice model"):
        export_voice(tmp_path / "other.pth", tmp_path / "o.onnx")


def test_isolated_export_runs_in_a_child_process_and_passes_errors_back(tmp_path: Path) -> None:
    # The app converts in a spawned process: PyTorch's libomp next to faiss' one aborts (D57).
    info = export_voice_isolated(tiny_checkpoint(tmp_path / "v.pth"), tmp_path / "v.onnx")
    assert info.sample_rate == 40000 and (tmp_path / "v.onnx").stat().st_size > 0
    junk = tmp_path / "junk.pth"
    junk.write_bytes(b"not a torch file")
    with pytest.raises(VoiceImportError, match="not an RVC voice model"):
        export_voice_isolated(junk, tmp_path / "o.onnx")
