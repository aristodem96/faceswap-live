"""Single source of truth for user settings, persisted as JSON between runs."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Self

logger = logging.getLogger(__name__)

APP_DIR_NAME = "FaceSwapLive"


def default_config_path() -> Path:
    """`~/Library/Application Support/FaceSwapLive/config.json` (see DECISIONS D6)."""
    return Path.home() / "Library" / "Application Support" / APP_DIR_NAME / "config.json"


@dataclass
class AppConfig:
    """All user-tunable settings. New fields must have defaults (old JSON files stay loadable)."""

    camera_index: int = 0
    capture_width: int = 1280
    capture_height: int = 720
    show_overlay: bool = True
    # Face detection (M2). Detection runs only when something needs faces (see
    # core.pipeline.pipeline_settings); there is no separate "detect" switch (DECISIONS D17).
    show_face_boxes: bool = True  # debug view: boxes + landmarks on the preview
    # Face swap (M3)
    swap_enabled: bool = True
    source_path: str = ""  # selected source photo
    # Source gallery (M6), in display order. Empty + source_path set = config from before M6.
    source_paths: list[str] = field(default_factory=list)
    # Square detector input, multiple of 32. Renamed from det_size (was 640) in M4: old saved
    # values are ignored on purpose (D23).
    detector_input_size: int = 320
    det_thresh: float = 0.5
    smooth_landmarks: bool = True  # One Euro filter on landmarks (M4, core.tracker)
    swap_model: str = "hyperswap_1a_256"  # core.swap_models.SWAP_MODELS id (D48)
    # 2 = saved after HyperSwap became the default; older configs move inswapper FP16 → HyperSwap
    # once (inswapper was the only real choice then, not a preference).
    swap_model_version: int = 2
    performance_mode: str = "low_latency"  # core.model_hub.PERFORMANCE_MODES id
    mask_shape: str = "oval"  # core.swapper.MASK_SHAPES: oval | outline | parsing (D34, D48)
    occlusion_mask: bool = False  # XSeg: hands/objects in front of the face stay visible (D48)
    color_match: bool = False  # swapped face takes the camera face's colors/brightness (D48)
    sharpen: int = 30  # % unsharp mask on the swapped face (D59), 0-100
    combine_same_person: bool = True  # average the photos of the selected person (D59)
    # Mouth mask (M5): keep the real mouth over the swapped face.
    mouth_mask: bool = False
    mouth_mask_size: int = 130  # % of the lip contour (100 = exactly the lips), 100-250
    mouth_mask_blur: int = 15  # soft edge, % of the mouth width, 0-50
    eyes_mask: bool = False  # keep the real eyes over the swapped face (D60)
    low_light_hint_closed: bool = False  # "add light" hint closed once → never shown again (D60)
    # Face enhancer (M7): "off" or core.enhancer.ENHANCERS id; blend strength in %.
    enhancer: str = "off"
    enhance_strength: int = 70
    # Virtual camera (M8): send the output to OBS Virtual Camera while the camera runs.
    virtual_camera: bool = False
    # Recording (M9): "" = ~/Movies/FaceSwap Live; sound from the default microphone.
    recordings_dir: str = ""
    record_audio: bool = True
    # Voice changer (M14, D50): semitones of pitch / timbre, virtual mic output ("" = BlackHole).
    # Not started automatically: it opens the microphone.
    voice_pitch: int = 0
    voice_timbre: int = 0
    voice_output: str = ""
    voice_stereo: str = "mac_apps"  # core.voice.STEREO_MODES: mac_apps | same (D53)
    # AI voice (M15, D54): "" = Pitch/Timbre, else a folder name in models/voices/.
    voice_model: str = ""
    voice_similarity: int = 50  # percent: how much the voice's index replaces your accent
    voice_lip_sync: bool = True  # delay the virtual camera by the voice's delay
    # Swap speed measured on this Mac (D45); re-measured when the chip or swap model changes.
    perf_chip: str = ""
    perf_model: str = ""
    perf_gpu_swap_ms: float = 0.0
    perf_ane_swap_ms: float = 0.0
    # Appearance (M10): dark | light | system (ui.theme, DECISIONS D43).
    theme: str = "dark"
    models_dir: str = ""  # empty = <project>/models

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Build from a dict: unknown keys are ignored, missing keys get defaults,
        values of the wrong type are replaced by the default."""
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            default_value = getattr(defaults, f.name)
            # JSON has no int/float distinction: accept an int for a float field.
            if type(default_value) is float and type(value) is int:
                value = float(value)
            # bool is a subclass of int: don't accept True for an int field and vice versa.
            if type(value) is not type(default_value):
                logger.warning("Config key %r has invalid value %r; using default", f.name, value)
                continue
            if isinstance(value, list):  # only lists of strings exist (source_paths)
                value = [v for v in value if isinstance(v, str)]
            kwargs[f.name] = value
        if (
            data.get("swap_model_version", 0) < 2
            and kwargs.get("swap_model") == "inswapper_128_fp16"
        ):
            kwargs["swap_model"] = defaults.swap_model
        return cls(**kwargs)

    def gallery_paths(self) -> list[str]:
        """Source photos to load at startup (migrates the single source_path of older configs)."""
        if self.source_paths:
            return list(self.source_paths)
        return [self.source_path] if self.source_path else []

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load from JSON; a missing or corrupt file yields defaults (never raises)."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as exc:
            logger.warning("Cannot read config %s (%s); using defaults", path, exc)
            return cls()
        if not isinstance(data, dict):
            logger.warning("Config %s is not a JSON object; using defaults", path)
            return cls()
        return cls.from_dict(data)

    def save(self, path: Path) -> None:
        """Atomic write: a crash mid-write never leaves a truncated config."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".config-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise


class ConfigAutosaver:
    """Saves the config when it differs from the last saved state (M10, DECISIONS D41).

    The UI changes `AppConfig` fields directly from many handlers; instead of hooking each one,
    the app calls `maybe_save()` from a timer every ~2 s and once more on exit. Comparing two
    small dicts is cheap; the file is written only after a change, so a crash loses at most a
    couple of seconds of settings.
    """

    def __init__(self, config: AppConfig, path: Path) -> None:
        self.config = config
        self.path = path
        self._saved = config.to_dict()
        self.save_count = 0

    def maybe_save(self) -> bool:
        """Write if changed since the last save. True if written. Never raises."""
        current = self.config.to_dict()
        if current == self._saved:
            return False
        try:
            self.config.save(self.path)
        except OSError as exc:
            logger.warning("Could not save config to %s: %s", self.path, exc)
            return False
        self._saved = current
        self.save_count += 1
        return True
