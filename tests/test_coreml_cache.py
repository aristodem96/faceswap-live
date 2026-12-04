"""Every CoreML session gets its own persistent compile cache directory (D56)."""

from __future__ import annotations

import os
from pathlib import Path

from faceswap.core.coreml_cache import COREML, with_model_cache

GPU = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}
ANE = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndNeuralEngine"}


def cache_of(providers: list[object]) -> str:
    entry = providers[0]
    assert isinstance(entry, tuple) and entry[0] == COREML
    return entry[1]["ModelCacheDirectory"]


def test_same_session_same_directory_other_setups_their_own(tmp_path: Path) -> None:
    model = tmp_path / "swap.onnx"
    model.write_bytes(b"model")
    root = tmp_path / "cache"

    def folder(options: dict[str, str] = GPU, **kw: object) -> str:
        return cache_of(with_model_cache([(COREML, options), "CPUExecutionProvider"], model,
                                         root=root, **kw))  # type: ignore[arg-type]  # fmt: skip

    first = folder()
    assert first == folder()  # the next launch finds the compiled model
    assert Path(first).is_dir() and Path(first).name.startswith("swap-")
    others = {folder(ANE), folder(fixed_dims={"time": 100}), folder(variant="bytes")}
    assert first not in others and len(others) == 3
    assert folder({**GPU, "SpecializationStrategy": "FastPrediction"}) == first  # load-time hint
    model.write_bytes(b"model v2")  # a replaced model file must not reuse the old compile
    os.utime(model, ns=(1, 1))
    assert folder() != first


def test_other_providers_untouched(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"m")
    given = [(COREML, {**GPU, "ModelCacheDirectory": "/mine"}), "CPUExecutionProvider"]
    assert with_model_cache(given, model, root=tmp_path) == given  # type: ignore[arg-type]
    assert with_model_cache(["CPUExecutionProvider"], model, root=tmp_path) == [
        "CPUExecutionProvider"
    ]


def test_unwritable_cache_only_costs_speed(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"m")
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    providers = [(COREML, GPU), "CPUExecutionProvider"]
    assert with_model_cache(providers, model, root=blocker) == providers  # type: ignore[arg-type]
