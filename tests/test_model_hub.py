from __future__ import annotations

from pathlib import Path

from faceswap.core.model_hub import DEFAULT_MODE, ModelHub, find_mode
from faceswap.core.models import LazyModel
from faceswap.core.swap_models import (
    DEFAULT_SWAP_MODEL,
    available_swap_models,
    resolve_swap_model,
)
from tests.fakes import FakeSwapper


def hub(models_dir: Path, **kwargs: object) -> ModelHub:
    return ModelHub(models_dir, det_size=320, det_thresh=0.5, **kwargs)  # type: ignore[arg-type]


def test_unknown_mode_falls_back_to_default() -> None:
    assert find_mode("nonsense").id == DEFAULT_MODE == "low_latency"
    assert len(find_mode("smooth").swap_units) == 2


def test_only_models_with_files_are_available(tmp_path: Path) -> None:
    assert available_swap_models(tmp_path) == []
    (tmp_path / "inswapper_128.onnx").write_bytes(b"x")
    assert [m.id for m in available_swap_models(tmp_path)] == ["inswapper_128"]
    # The default FP16 model is missing → the available FP32 one is used instead.
    assert resolve_swap_model(DEFAULT_SWAP_MODEL, tmp_path).id == "inswapper_128"
    assert resolve_swap_model("unknown", tmp_path).id == "inswapper_128"


def test_hub_caches_models_per_compute_unit(tmp_path: Path) -> None:
    h = hub(tmp_path)
    low = h.swappers(DEFAULT_SWAP_MODEL, "low_latency")
    smooth = h.swappers(DEFAULT_SWAP_MODEL, "smooth")
    assert len(low) == 1 and len(smooth) == 2
    assert smooth[0] is low[0]  # same GPU session reused
    assert h.swappers(DEFAULT_SWAP_MODEL, "smooth")[1] is smooth[1]
    assert h.detector("low_latency") is h.detector("low_latency")
    assert h.detector("smooth") is not h.detector("low_latency")  # ANE vs GPU detector


def test_fixed_models_override_choice(tmp_path: Path) -> None:
    fixed: LazyModel[FakeSwapper] = LazyModel("sw", FakeSwapper)
    h = hub(tmp_path, swapper=fixed)
    assert h.swappers("anything", "smooth") == [fixed]


def test_enhancer_placement_per_mode(tmp_path: Path) -> None:
    hub = ModelHub(tmp_path, det_size=320, det_thresh=0.5)
    assert hub.enhancer_units("off", "low_latency") is None
    # GPEN runs on the Neural Engine next to the GPU swap; the detector moves to the GPU.
    assert hub.enhancer_units("gpen_bfr_256", "low_latency") == "CPUAndNeuralEngine"
    assert hub.detector_device("low_latency", "gpen_bfr_256") == "gpu"
    assert hub.detector_device("low_latency") == "ane"
    # GFPGAN is too slow on the ANE: GPU, detector stays on the ANE.
    assert hub.enhancer_units("gfpgan_1.4", "low_latency") == "CPUAndGPU"
    assert hub.detector_device("low_latency", "gfpgan_1.4") == "ane"
    # Smooth: GPEN replaces the ANE swap worker (same layout as low_latency + GPEN).
    assert hub.enhancer_units("gpen_bfr_256", "smooth") == "CPUAndNeuralEngine"
    assert hub.detector_device("smooth", "gpen_bfr_256") == "gpu"
    assert hub.swap_units("smooth") == ("CPUAndGPU", "CPUAndNeuralEngine")
    assert hub.swap_units("smooth", "gpen_bfr_256") == ("CPUAndGPU",)
    assert hub.swap_units("smooth", "gfpgan_1.4") == ("CPUAndGPU", "CPUAndNeuralEngine")
    assert hub.swap_units("low_latency", "gpen_bfr_256") == ("CPUAndGPU",)
    assert hub.enhancer("gpen_bfr_256", "low_latency") is None  # file missing in tmp_path
    (tmp_path / "gpen_bfr_256.onnx").write_bytes(b"x")
    lazy = hub.enhancer("gpen_bfr_256", "low_latency")
    assert lazy is not None and lazy is hub.enhancer("gpen_bfr_256", "low_latency")
    assert lazy is hub.enhancer("gpen_bfr_256", "smooth")  # same ANE session in both modes
    hub.reset()
    assert hub.enhancer("gpen_bfr_256", "low_latency") is not lazy


def test_light_mode_is_low_latency_with_a_cap() -> None:
    light, low = find_mode("light"), find_mode("low_latency")
    assert light.max_fps == 15.0 and low.max_fps == 0.0
    assert (light.detector_device, light.swap_units) == (low.detector_device, low.swap_units)
