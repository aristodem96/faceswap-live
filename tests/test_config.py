from __future__ import annotations

import json
from pathlib import Path

from faceswap.config import AppConfig, ConfigAutosaver, default_config_path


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


def test_source_paths_roundtrip_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    AppConfig(source_paths=["/a.png", "/b.png"], source_path="/b.png").save(path)
    loaded = AppConfig.load(path)
    assert loaded.source_paths == ["/a.png", "/b.png"] and loaded.source_path == "/b.png"
    assert AppConfig.from_dict({"source_paths": ["/a.png", 3, None]}).source_paths == ["/a.png"]
    assert AppConfig.from_dict({"source_paths": "/a.png"}).source_paths == []


def test_gallery_paths_migrates_single_source() -> None:
    assert AppConfig().gallery_paths() == []
    assert AppConfig(source_path="/me.png").gallery_paths() == ["/me.png"]
    both = AppConfig(source_path="/b.png", source_paths=["/a.png", "/b.png"])
    assert both.gallery_paths() == ["/a.png", "/b.png"]


def test_autosaver_writes_only_after_a_change(tmp_path: Path) -> None:
    path = tmp_path / "cfg" / "config.json"
    config = AppConfig()
    saver = ConfigAutosaver(config, path)
    assert not saver.maybe_save() and not path.exists()  # nothing changed yet
    config.enhance_strength = 40
    assert saver.maybe_save() and AppConfig.load(path).enhance_strength == 40
    assert not saver.maybe_save() and saver.save_count == 1
    config.source_paths.append("/x/me.jpg")  # in-place list change is noticed too
    assert saver.maybe_save() and AppConfig.load(path).source_paths == ["/x/me.jpg"]


def test_autosaver_survives_unwritable_path(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    config = AppConfig()
    saver = ConfigAutosaver(config, blocker / "config.json")
    config.enhance_strength = 10
    assert saver.maybe_save() is False  # logged, no exception


def test_old_config_moves_from_inswapper_to_hyperswap_once() -> None:
    from faceswap.config import AppConfig

    old = AppConfig.from_dict({"swap_model": "inswapper_128_fp16"})  # saved before D48
    assert old.swap_model == "hyperswap_1a_256" and old.swap_model_version == 2
    chosen = AppConfig.from_dict({"swap_model": "inswapper_128_fp16", "swap_model_version": 2})
    assert chosen.swap_model == "inswapper_128_fp16"  # picked again after the switch: kept
    assert AppConfig.from_dict({"swap_model": "inswapper_128"}).swap_model == "inswapper_128"
