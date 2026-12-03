from __future__ import annotations

import json
from pathlib import Path

from faceswap.config import AppConfig, default_config_path


def test_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "config.json"
    cfg = AppConfig(camera_index=2, capture_width=640, capture_height=480)
    cfg.save(path)
    assert AppConfig.load(path) == cfg


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    assert AppConfig.load(tmp_path / "nope.json") == AppConfig()


def test_corrupt_file_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    assert AppConfig.load(path) == AppConfig()


def test_non_object_json_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("[1, 2]", encoding="utf-8")
    assert AppConfig.load(path) == AppConfig()


def test_unknown_keys_ignored_and_missing_keys_default() -> None:
    cfg = AppConfig.from_dict({"camera_index": 1, "from_the_future": True})
    assert cfg == AppConfig(camera_index=1)


def test_wrong_types_fall_back_to_default() -> None:
    cfg = AppConfig.from_dict({"camera_index": "1", "capture_width": True, "capture_height": 360})
    assert cfg == AppConfig(capture_height=360)


def test_save_is_valid_json_and_leaves_no_temp_files(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    AppConfig().save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["camera_index"] == 0
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_default_path_is_in_application_support() -> None:
    path = default_config_path()
    assert path.name == "config.json"
    assert path.parent.name == "FaceSwapLive"
    assert path.parent.parent.name == "Application Support"
