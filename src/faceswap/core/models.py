"""Model locations, presence checks and background (lazy) loading.

Loading CoreML sessions takes seconds (model compilation), so models load in a background
thread and the pipeline keeps showing frames until they are ready.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Generic, Literal, TypeVar

from faceswap.core.errors import FaceSwapError, ModelLoadError, ModelNotFoundError

logger = logging.getLogger(__name__)

M = TypeVar("M")
LoadState = Literal["idle", "loading", "ready", "failed"]

# src/faceswap/core/models.py -> project root (the package is installed in editable mode).
PROJECT_DIR = Path(__file__).resolve().parents[3]
DOWNLOAD_HINT = "Restart the app to download it, or run: uv run python scripts/download_models.py"
APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "FaceSwapLive"


def is_frozen() -> bool:
    """True inside the packaged FaceSwap Live.app (PyInstaller, DECISIONS D46)."""
    return bool(getattr(sys, "frozen", False))


_INSIGHTFACE_IMPORT_LOCK = threading.Lock()


def import_insightface() -> None:
    """Import the insightface submodules we use, one thread at a time.

    Models load in parallel threads; two threads importing insightface's (mutually importing)
    submodules at the same moment can trip Python's import deadlock detection
    (`_DeadlockError`), which failed the detector/landmarks load at random. Once imported, the
    modules are cached and this is a no-op.
    """
    with _INSIGHTFACE_IMPORT_LOCK:
        import insightface.app
        import insightface.app.common
        import insightface.model_zoo
        import insightface.model_zoo.arcface_onnx  # noqa: F401


def default_models_dir() -> Path:
    """<project>/models when run from source; the .app can't write into itself, so a packaged
    app keeps models in ~/Library/Application Support/FaceSwapLive/models (D46)."""
    return APP_SUPPORT_DIR / "models" if is_frozen() else PROJECT_DIR / "models"


def resolve_models_dir(configured: str) -> Path:
    return Path(configured).expanduser() if configured else default_models_dir()


def require_files(directory: Path, filenames: Iterable[str]) -> None:
    """Raise ModelNotFoundError listing every missing file."""
    missing = [name for name in filenames if not (directory / name).is_file()]
    if missing:
        raise ModelNotFoundError(
            f"Missing model file(s) in {directory}: {', '.join(missing)}. {DOWNLOAD_HINT}"
        )


class LazyModel(Generic[M]):
    """Loads a model once, in a background thread, on first request. Thread-safe.

    `get()` never blocks: it returns the model when ready, otherwise None (check `state` /
    `error`). A failed load is not retried.
    """

    def __init__(self, name: str, factory: Callable[[], M]) -> None:
        self.name = name
        self._factory = factory
        self._lock = threading.Lock()
        self._state: LoadState = "idle"
        self._model: M | None = None
        self._error: FaceSwapError | None = None
        self._done = threading.Event()
        self._callbacks: list[Callable[[LazyModel[M]], None]] = []

    @property
    def state(self) -> LoadState:
        with self._lock:
            return self._state

    @property
    def error(self) -> FaceSwapError | None:
        with self._lock:
            return self._error

    def add_done_callback(self, callback: Callable[[LazyModel[M]], None]) -> None:
        """Call `callback(self)` once loading finished (ready or failed) — immediately if it
        already has. Runs in the loader thread otherwise: marshal to the UI thread yourself."""
        with self._lock:
            if self._state not in ("ready", "failed"):
                self._callbacks.append(callback)
                return
        callback(self)

    def request(self) -> None:
        """Start loading in the background if not started yet."""
        with self._lock:
            if self._state != "idle":
                return
            self._state = "loading"
        threading.Thread(target=self._load, name=f"load-{self.name}", daemon=True).start()

    def get(self) -> M | None:
        self.request()
        with self._lock:
            return self._model

    def wait(self, timeout_s: float | None = None) -> M | None:
        """Blocking variant for scripts/tests."""
        self.request()
        self._done.wait(timeout_s)
        return self.get()

    def _load(self) -> None:
        try:
            model = self._factory()
        except FaceSwapError as exc:
            self._finish(None, exc)
        except Exception as exc:
            logger.exception("Failed to load %s", self.name)
            self._finish(None, ModelLoadError(f"Failed to load {self.name}: {exc}"))
        else:
            self._finish(model, None)

    def _finish(self, model: M | None, error: FaceSwapError | None) -> None:
        with self._lock:
            self._model = model
            self._error = error
            self._state = "ready" if error is None else "failed"
            callbacks, self._callbacks = self._callbacks, []
        if error is not None:
            logger.error("%s", error)
        else:
            logger.info("%s loaded", self.name)
        self._done.set()
        for callback in callbacks:
            try:
                callback(self)
            except Exception:
                logger.exception("Callback for %s failed", self.name)
