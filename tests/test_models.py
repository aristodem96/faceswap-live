from __future__ import annotations

from pathlib import Path

import pytest

from faceswap.core.errors import ModelLoadError, ModelNotFoundError
from faceswap.core.models import LazyModel, require_files, resolve_models_dir


def test_lazy_model_loads_once_in_background() -> None:
    calls: list[int] = []

    def factory() -> str:
        calls.append(1)
        return "model"

    lazy = LazyModel("x", factory)
    assert lazy.state == "idle"
    assert lazy.wait(2.0) == "model"
    lazy.request()
    assert lazy.get() == "model"
    assert lazy.state == "ready"
    assert calls == [1]


def test_lazy_model_keeps_faceswap_error() -> None:
    err = ModelNotFoundError("missing")

    def factory() -> str:
        raise err

    lazy = LazyModel("x", factory)
    assert lazy.wait(2.0) is None
    assert lazy.state == "failed"
    assert lazy.error is err


def test_lazy_model_wraps_unexpected_error() -> None:
    def factory() -> str:
        raise RuntimeError("boom")

    lazy = LazyModel("x", factory)
    assert lazy.wait(2.0) is None
    assert isinstance(lazy.error, ModelLoadError)
    assert "boom" in str(lazy.error)


def test_require_files_lists_all_missing(tmp_path: Path) -> None:
    (tmp_path / "a.onnx").write_bytes(b"")
    require_files(tmp_path, ["a.onnx"])
    with pytest.raises(ModelNotFoundError, match=r"b\.onnx, c\.onnx.*download_models"):
        require_files(tmp_path, ["a.onnx", "b.onnx", "c.onnx"])


def test_resolve_models_dir(tmp_path: Path) -> None:
    assert resolve_models_dir(str(tmp_path)) == tmp_path
    assert resolve_models_dir("").name == "models"


def test_done_callback_before_and_after_load() -> None:
    lazy = LazyModel("x", lambda: "model")
    seen: list[str] = []
    lazy.add_done_callback(lambda m: seen.append(f"early:{m.state}"))
    lazy.wait(2.0)
    lazy.add_done_callback(lambda m: seen.append(f"late:{m.state}"))
    assert seen == ["early:ready", "late:ready"]


def test_packaged_app_keeps_models_in_application_support(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from faceswap.core.models import APP_SUPPORT_DIR, PROJECT_DIR, default_models_dir

    assert default_models_dir() == PROJECT_DIR / "models"  # run from source
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert default_models_dir() == APP_SUPPORT_DIR / "models"
    assert resolve_models_dir("") == APP_SUPPORT_DIR / "models"
