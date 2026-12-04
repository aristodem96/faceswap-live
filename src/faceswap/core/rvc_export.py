"""RVC voice `.pth` → ONNX for real-time use (M15, DECISIONS D54). Needs PyTorch: imported lazily,
only when the user adds a voice; the live voice runs on onnxruntime.

The exported model takes the whole context window (better pronunciation) but synthesizes only
the frames from `skip_head` on, like RVC's own real-time mode (`infer(..., rate)`): 85 ms
instead of 675 ms for a 2.8 s window on the M3 Pro CPU. The prior noise is scaled by 0.66666
inside the model, as in RVC's `infer` (the upstream ONNX export left it to the caller).

`.pth` files are read with `torch.load(weights_only=True)`: plain tensors only, so a downloaded
file cannot run code while loading (pickle).

The app converts in a separate process (`export_voice_isolated`, DECISIONS D57): PyTorch and
faiss-cpu each bundle their own `libomp.dylib`, and OpenMP aborts the whole process when a second
copy initializes (the app crashed adding a voice after a voice index had been loaded).
"""

from __future__ import annotations

import logging
import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faceswap.core.errors import FaceSwapError

logger = logging.getLogger(__name__)

CONTENT_DIM = 768  # RVC v2 = ContentVec layer 12
NOISE_SCALE = 0.66666
INPUTS = ("phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd", "skip_head")
EXPORT_FRAMES = 300
OPSET = 17


class VoiceImportError(FaceSwapError):
    """A voice model cannot be added (wrong format, unsupported kind, no consent…)."""


@dataclass(frozen=True, slots=True)
class CheckpointInfo:
    sample_rate: int  # 32000 / 40000 / 48000
    version: str  # "v2"
    epochs: str  # the trainer's note, e.g. "300epoch"


def load_checkpoint(path: Path) -> dict[str, Any]:
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # not a torch file, or holds more than plain tensors
        raise VoiceImportError(
            f"{path.name} is not an RVC voice model (cannot read it safely: {exc})"
        ) from exc
    if not isinstance(checkpoint, dict) or "weight" not in checkpoint or "config" not in checkpoint:
        raise VoiceImportError(
            f"{path.name} is not an RVC voice model. Look for an RVC v2 .pth file (~50-60 MB); "
            "training checkpoints (G_*.pth, D_*.pth) and so-vits-svc models do not work."
        )
    return checkpoint


def checkpoint_info(checkpoint: dict[str, Any]) -> CheckpointInfo:
    version = str(checkpoint.get("version", "v1"))
    if version != "v2":
        raise VoiceImportError(
            f"This is an RVC {version} model; only RVC v2 models are supported (most voices "
            "made since mid-2023 are v2)."
        )
    if int(checkpoint.get("f0", 1)) != 1:
        raise VoiceImportError(
            "This voice model was trained without pitch (f0 = 0) and would sound flat; "
            "use a model with pitch."
        )
    return CheckpointInfo(
        sample_rate=int(checkpoint["config"][-1]),
        version=version,
        epochs=str(checkpoint.get("info", "")),
    )


def export_voice(pth: Path, onnx_path: Path) -> CheckpointInfo:
    """Convert an RVC v2 `.pth` to the real-time ONNX model. Raises VoiceImportError."""
    import torch

    from faceswap.third_party.rvc.models_onnx import SynthesizerTrnMsNSFsidM

    checkpoint = load_checkpoint(pth)
    info = checkpoint_info(checkpoint)
    config = list(checkpoint["config"])
    config[-3] = checkpoint["weight"]["emb_g.weight"].shape[0]  # speaker count
    synthesizer: Any = SynthesizerTrnMsNSFsidM  # untyped upstream code
    net = synthesizer(*config, is_half=False, version=info.version)
    # strict=False: the posterior encoder (enc_q) is only used in training, so it is absent.
    result = net.load_state_dict(
        {k: v.float() for k, v in checkpoint["weight"].items()}, strict=False
    )
    missing = [k for k in result.missing_keys if not k.startswith("enc_q.")]
    if missing or result.unexpected_keys:
        raise VoiceImportError(
            f"{pth.name}: unexpected model layout (missing {missing[:3]}, "
            f"unexpected {list(result.unexpected_keys)[:3]})"
        )
    net.eval()

    class Realtime(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net

        def forward(
            self,
            phone: torch.Tensor,
            phone_lengths: torch.Tensor,
            pitch: torch.Tensor,
            pitchf: torch.Tensor,
            ds: torch.Tensor,
            rnd: torch.Tensor,
            skip_head: torch.Tensor,
        ) -> torch.Tensor:
            g = self.net.emb_g(ds).unsqueeze(-1)
            m_p, logs_p, x_mask = self.net.enc_p(phone, pitch, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * rnd * NOISE_SCALE) * x_mask
            head = skip_head[0]
            z_p, x_mask, f0 = z_p[:, :, head:], x_mask[:, :, head:], pitchf[:, head:]
            z = self.net.flow(z_p, x_mask, g=g, reverse=True)
            out: torch.Tensor = self.net.dec(z * x_mask, f0, g=g)
            return out

    n = EXPORT_FRAMES
    example = (
        torch.rand(1, n, CONTENT_DIM),
        torch.tensor([n]).long(),
        torch.randint(5, 255, (1, n)),
        torch.rand(1, n) * 300,
        torch.LongTensor([0]),
        torch.randn(1, int(config[2]), n),  # prior noise: inter_channels (192 in RVC)
        torch.tensor([n // 2]).long(),
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")  # tracer warnings about python ints: checked in tests
        torch.onnx.export(
            Realtime().eval(),
            example,
            str(onnx_path),
            dynamo=False,
            opset_version=OPSET,
            do_constant_folding=True,
            input_names=list(INPUTS),
            output_names=["audio"],
            dynamic_axes={"phone": [1], "pitch": [1], "pitchf": [1], "rnd": [2], "audio": [2]},
        )
    logger.info("Exported %s → %s (%d Hz, %s)", pth.name, onnx_path, info.sample_rate, info.epochs)
    return info


def export_voice_isolated(pth: Path, onnx_path: Path) -> CheckpointInfo:
    """`export_voice` in a fresh child process (spawn): keeps PyTorch's OpenMP runtime away from
    faiss' one in the app (D57), and a native crash there becomes a VoiceImportError."""
    context = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
            return pool.submit(export_voice, pth, onnx_path).result()
    except BrokenProcessPool as exc:
        raise VoiceImportError(
            f"Converting {pth.name} crashed (the converter process stopped). The file may be "
            "damaged or not an RVC v2 voice."
        ) from exc
