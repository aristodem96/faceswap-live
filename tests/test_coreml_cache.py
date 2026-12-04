"""Every CoreML session gets its own persistent compile cache directory (D56)."""

from __future__ import annotations

import os
from pathlib import Path

from faceswap.core.coreml_cache import (
    COREML,
    DELETING_SUFFIX,
    USED_MARKER,
    is_cached,
    prune_cache,
    session_cache_dir,
    with_model_cache,
)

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


def make_folder(model: Path, root: Path, size: int, last_used: float, **kw: object) -> Path:
    """A cache folder as a real session leaves it: signature, a compiled model, a use mark."""
    folder = session_cache_dir(model, GPU, root=root, **kw)  # type: ignore[arg-type]
    (folder / "123" / "model").mkdir(parents=True)
    (folder / "123" / "model" / "weight.bin").write_bytes(b"w" * size)
    (folder / USED_MARKER).touch()
    os.utime(folder / USED_MARKER, (last_used, last_used))
    return folder


def test_prune_removes_stale_unused_and_oldest_over_the_limit(tmp_path: Path) -> None:
    now = 1_000_000_000.0
    day = 86400.0
    root = tmp_path / "cache"
    models = []
    for name in ("a", "b", "c", "d", "gone"):
        models.append(tmp_path / f"{name}.onnx")
        models[-1].write_bytes(name.encode())
    a, b, c, d, gone = models
    old = make_folder(a, root, 10_000, now - 40 * day)  # unused for 40 days
    lru = make_folder(b, root, 10_000, now - 5 * day)  # oldest of the rest: goes over the limit
    kept = make_folder(c, root, 10_000, now - 2 * day)
    recent = make_folder(d, root, 50_000, now - 3600)  # over the limit alone, but used today
    stale = make_folder(gone, root, 1_000, now - 60)
    gone.unlink()  # model deleted: its folder can never be used again
    unrelated = root / "not-ours"
    unrelated.mkdir()
    half = root / ("x-0123456789abcdef" + DELETING_SUFFIX)
    half.mkdir()

    result = prune_cache(root, max_bytes=65_000, keep_recent_s=day, now=now)

    assert not old.exists() and not lru.exists() and not stale.exists() and not half.exists()
    assert kept.exists() and recent.exists() and unrelated.exists()
    assert result.removed == 3 and result.kept_bytes <= 65_000


def test_cache_in_use_is_marked_and_kept(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"m")
    root = tmp_path / "cache"
    assert not is_cached(model, GPU, root=root)  # the signature alone is not a compiled model
    folder = Path(cache_of(with_model_cache([(COREML, GPU)], model, root=root)))
    assert (folder / USED_MARKER).exists()
    (folder / "123").mkdir()
    assert is_cached(model, GPU, root=root)
    assert prune_cache(root, max_bytes=0).removed == 0  # used just now
