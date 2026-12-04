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

Each folder is about twice its model's size (the converted model plus its compiled copy), so the
cache is pruned on every start (`prune_cache`, D62): folders of models that are gone or were
replaced are removed, then folders unused for `MAX_UNUSED_DAYS`, then the least recently used
ones while the cache is over `MAX_CACHE_BYTES`. Folders used within `KEEP_RECENT_S` are kept:
recompiling a model the user needs takes minutes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from faceswap.utils.paths import cache_dir

logger = logging.getLogger(__name__)

COREML = "CoreMLExecutionProvider"
CACHE_SUBDIR = "CoreML"

Provider = str | tuple[str, dict[str, str]]

SIGNATURE_FILE = "signature.json"  # what the folder was made for (to spot stale folders)
USED_MARKER = ".last_used"  # touched whenever a session loads from the folder
DELETING_SUFFIX = ".deleting"  # renamed before removal: a half-deleted folder is never reused
FOLDER_NAME = re.compile(r"^.+-[0-9a-f]{16}$")
MAX_CACHE_BYTES = 10 * 1024**3
MAX_UNUSED_DAYS = 30
KEEP_RECENT_S = 24 * 3600.0

# Held while a folder is marked as used or picked for removal, so the cleanup thread never
# removes a folder a session is about to load from.
_lock = threading.Lock()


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
    signature_file = folder / SIGNATURE_FILE
    if not signature_file.exists():
        signature_file.write_text(json.dumps(signature, sort_keys=True))
    return folder


def _has_compiled_model(folder: Path) -> bool:
    return any(child.is_dir() for child in folder.iterdir())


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
    return _has_compiled_model(folder)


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
            _mark_used(folder)
            result.append((name, {**options, "ModelCacheDirectory": str(folder)}))
        else:
            result.append(provider)
    return result


def _mark_used(folder: Path) -> None:
    try:
        with _lock:
            (folder / USED_MARKER).touch()
    except OSError as exc:
        logger.debug("Cannot mark %s as used: %s", folder.name, exc)


def _last_used(folder: Path) -> float:
    for candidate in (folder / USED_MARKER, folder):
        try:
            return candidate.stat().st_mtime
        except OSError:
            continue
    return 0.0


def _size(folder: Path) -> int:
    total = 0
    for parent, _dirs, files in os.walk(folder):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(parent, name)).st_size
    return total


def _is_stale(folder: Path) -> bool:
    """True if the folder was made for a model file that is gone or was replaced: no session
    can ever load from it again. Folders without a signature (older caches) are never stale."""
    try:
        signature = json.loads((folder / SIGNATURE_FILE).read_text())
        model = Path(signature["model"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    try:
        stat = model.stat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return bool(
        stat.st_size != signature.get("size") or stat.st_mtime_ns != signature.get("mtime_ns")
    )


@dataclass(frozen=True)
class PruneResult:
    removed: int = 0
    freed_bytes: int = 0
    kept_bytes: int = 0


def prune_cache(
    root: Path | None = None,
    *,
    max_bytes: int = MAX_CACHE_BYTES,
    max_unused_s: float = MAX_UNUSED_DAYS * 86400.0,
    keep_recent_s: float = KEEP_RECENT_S,
    now: float | None = None,
) -> PruneResult:
    """Remove stale, long unused and (over `max_bytes`) least recently used cache folders.
    Only folders this module made are touched. Safe to run while sessions are created."""
    root = root or coreml_cache_root()
    now = time.time() if now is None else now
    try:
        entries = list(root.iterdir())
    except OSError:
        return PruneResult()
    for leftover in entries:  # a removal cut short by quitting the app
        if leftover.is_dir() and leftover.name.endswith(DELETING_SUFFIX):
            shutil.rmtree(leftover, ignore_errors=True)
    folders = [p for p in entries if p.is_dir() and FOLDER_NAME.match(p.name)]
    folders.sort(key=_last_used)  # least recently used first
    sizes = {folder: _size(folder) for folder in folders}
    total = sum(sizes.values())
    removed = freed = 0
    for folder in folders:
        idle = now - _last_used(folder)
        if not (_is_stale(folder) or idle > max_unused_s or total > max_bytes):
            continue
        if _remove(folder, now, keep_recent_s, always=_is_stale(folder)):
            removed += 1
            freed += sizes[folder]
            total -= sizes[folder]
    if removed:
        logger.info(
            "CoreML cache: removed %d unused folders (%.1f GB), %.1f GB left",
            removed,
            freed / 1024**3,
            total / 1024**3,
        )
    return PruneResult(removed, freed, total)


def _remove(folder: Path, now: float, keep_recent_s: float, *, always: bool) -> bool:
    with _lock:  # a session may have just picked this folder
        if not always and now - _last_used(folder) < keep_recent_s:
            return False
        doomed = folder.with_name(folder.name + DELETING_SUFFIX)
        try:
            folder.rename(doomed)
        except OSError as exc:
            logger.debug("Cannot remove %s: %s", folder.name, exc)
            return False
    shutil.rmtree(doomed, ignore_errors=True)
    return True


def start_cache_cleanup() -> threading.Thread:
    """Run `prune_cache` in a background thread (the app start does not wait for it)."""

    def run() -> None:
        try:
            prune_cache()
        except Exception:  # cleanup must never break the app
            logger.exception("CoreML cache cleanup failed")

    thread = threading.Thread(target=run, name="coreml-cache-cleanup", daemon=True)
    thread.start()
    return thread
