"""A persistent CoreML compile cache for every ONNX Runtime session of the app (DECISIONS D56).

Without `ModelCacheDirectory`, ONNX Runtime converts the model into a new temporary CoreML model
on every session, and macOS compiles it again and keeps the result in its own cache
(~/Library/Caches/<python or app id>/com.apple.e5rt.e5bundlecache) under a key that is never
used again: that cache grew by ~1 GB per launch (55 GB in two days), and when macOS cleared it
under disk pressure the AI voice took 66 s instead of 2 s to start.

With a stable `ModelCacheDirectory` the converted model is reused, so macOS finds its compiled
copy too (checked: +0 new system cache entries on the second launch).

ONNX Runtime keys its cache by the model path only, not by the input sizes or compute units of
the session, so every distinct session gets its own directory here: model file (path, size,
modification time), CoreML options, fixed input sizes, the ONNX Runtime version and anything
else the caller says changes the converted model.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from faceswap.utils.paths import cache_dir

logger = logging.getLogger(__name__)

COREML = "CoreMLExecutionProvider"
CACHE_SUBDIR = "CoreML"

Provider = str | tuple[str, dict[str, str]]


def coreml_cache_root() -> Path:
    return cache_dir() / CACHE_SUBDIR


LOAD_TIME_KEYS = frozenset({"ModelCacheDirectory", "SpecializationStrategy"})


def session_cache_dir(
    model_path: Path,
    coreml_options: Mapping[str, str],
    *,
    fixed_dims: Mapping[str, int] | None = None,
    variant: str = "",
    root: Path | None = None,
) -> Path:
    """The directory for one model + session setup (created)."""
    import onnxruntime as ort

    path = model_path.resolve()
    stat = path.stat()
    # Load-time hints don't change the compiled model: caches made before stay valid.
    options = {k: str(v) for k, v in coreml_options.items() if k not in LOAD_TIME_KEYS}
    signature = {
        "model": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "options": options,
        "fixed_dims": dict(fixed_dims or {}),
        "variant": variant,
        "onnxruntime": ort.__version__,
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    folder = (root or coreml_cache_root()) / f"{path.stem}-{digest}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def is_cached(
    model_path: Path,
    coreml_options: Mapping[str, str],
    *,
    fixed_dims: Mapping[str, int] | None = None,
    root: Path | None = None,
) -> bool:
    """True if this session was compiled before (its next load is fast, unless macOS cleared
    its own part of the cache)."""
    try:
        folder = session_cache_dir(model_path, coreml_options, fixed_dims=fixed_dims, root=root)
    except OSError:
        return False
    return any(folder.iterdir())


def with_model_cache(
    providers: Sequence[Provider],
    model_path: Path,
    *,
    fixed_dims: Mapping[str, int] | None = None,
    variant: str = "",
    root: Path | None = None,
) -> list[Provider]:
    """`providers` with a `ModelCacheDirectory` for the CoreML entry (other entries as given).
    A cache that cannot be created only costs speed: the providers are returned unchanged."""
    result: list[Provider] = []
    for provider in providers:
        name, options = (provider, {}) if isinstance(provider, str) else provider
        if name == COREML and "ModelCacheDirectory" not in options:
            try:
                folder = session_cache_dir(
                    model_path, options, fixed_dims=fixed_dims, variant=variant, root=root
                )
            except OSError as exc:
                logger.warning("No CoreML cache for %s: %s", model_path.name, exc)
                result.append(provider)
                continue
            result.append((name, {**options, "ModelCacheDirectory": str(folder)}))
        else:
            result.append(provider)
    return result
