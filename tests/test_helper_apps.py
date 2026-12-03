from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from faceswap.core import helper_apps
from faceswap.core.helper_apps import (
    BLACKHOLE,
    OBS,
    HelperInstallError,
    blackhole_installed,
    install_blackhole_pkg,
    install_helpers,
    install_obs_dmg,
    obs_installed,
    run_as_admin,
)
from faceswap.core.model_catalog import DownloadCancelled, DownloadError


class FakeRun:
    """Records commands; `fail` maps a program name to (returncode, stderr)."""

    def __init__(self, fail: dict[str, tuple[int, str]] | None = None, on: Any = None) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail or {}
        self.on = on

    def __call__(self, cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        if self.on is not None:
            self.on(cmd)
        code, err = self.fail.get(Path(cmd[0]).name, (0, ""))
        return subprocess.CompletedProcess(cmd, code, "", err)


def test_specs_are_pinned_and_sized() -> None:
    for spec in (BLACKHOLE, OBS):
        assert spec.sha256 and len(spec.sha256) == 64 and spec.size > 0
        assert spec.url.startswith("https://") and spec.license
    assert BLACKHOLE.filename.endswith(".pkg") and OBS.filename.endswith(".dmg")


def test_installed_checks(tmp_path: Path) -> None:
    assert not blackhole_installed(tmp_path / "BlackHole2ch.driver")
    (tmp_path / "BlackHole2ch.driver").mkdir()
    assert blackhole_installed(tmp_path / "BlackHole2ch.driver")
    assert not obs_installed([tmp_path])
    (tmp_path / "OBS.app").mkdir()
    assert obs_installed([tmp_path / "nope", tmp_path])


def test_admin_script_is_quoted_for_applescript() -> None:
    run = FakeRun()
    run_as_admin('echo "a\\b"', 'Say "hi"', run)
    cmd = run.calls[0]
    assert cmd[:2] == ["/usr/bin/osascript", "-e"]
    assert cmd[2] == (
        'do shell script "echo \\"a\\\\b\\"" with prompt "Say \\"hi\\"" '
        "with administrator privileges"
    )


def test_admin_cancel_and_failure() -> None:
    with pytest.raises(DownloadCancelled):
        run_as_admin("true", "p", FakeRun({"osascript": (1, "User canceled. (-128)")}))
    with pytest.raises(HelperInstallError, match="boom"):
        run_as_admin("true", "p", FakeRun({"osascript": (1, "boom")}))


def test_blackhole_pkg_installs_and_restarts_audio(tmp_path: Path) -> None:
    run = FakeRun()
    install_blackhole_pkg(tmp_path / "Black Hole.pkg", run)
    script = run.calls[0][2]
    assert "/usr/sbin/installer -pkg '" in script and "Black Hole.pkg' -target /" in script
    assert "coreaudiod" in script and "administrator privileges" in script


def test_obs_dmg_is_mounted_copied_and_detached(tmp_path: Path) -> None:
    apps = tmp_path / "Applications"
    apps.mkdir()

    def on(cmd: list[str]) -> None:
        if cmd[1] == "attach":  # the mounted image contains OBS.app
            (Path(cmd[cmd.index("-mountpoint") + 1]) / "OBS.app").mkdir()

    run = FakeRun(on=on)
    assert install_obs_dmg(tmp_path / "obs.dmg", apps, run) == apps / "OBS.app"
    programs = [
        Path(c[0]).name + (" " + c[1] if Path(c[0]).name == "hdiutil" else "") for c in run.calls
    ]
    assert programs == ["hdiutil attach", "ditto", "hdiutil detach"]
    assert run.calls[1][2] == str(apps / "OBS.app")


def test_obs_copy_falls_back_to_admin_and_always_detaches(tmp_path: Path) -> None:
    def on(cmd: list[str]) -> None:
        if cmd[1] == "attach":
            (Path(cmd[cmd.index("-mountpoint") + 1]) / "OBS.app").mkdir()

    run = FakeRun({"ditto": (1, "Permission denied")}, on=on)
    install_obs_dmg(tmp_path / "obs.dmg", tmp_path, run)
    assert [Path(c[0]).name for c in run.calls][-2:] == ["osascript", "hdiutil"]

    empty = FakeRun()  # image without OBS.app
    with pytest.raises(HelperInstallError, match="not found"):
        install_obs_dmg(tmp_path / "obs.dmg", tmp_path, empty)
    assert empty.calls[-1][1] == "detach"


def test_install_helpers_checks_the_hash_before_installing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed: list[str] = []
    monkeypatch.setattr(
        helper_apps, "install_blackhole_pkg", lambda p, run: installed.append(p.name)
    )
    progress: list[int] = []

    def fetch(spec: Any, path: Path, report: Any, cancel: Any) -> str:
        path.write_bytes(b"x")
        report(1, 1)
        return spec.sha256

    install_helpers([BLACKHOLE], None, lambda s, d, t: progress.append(d), fetch=fetch)
    assert installed == [BLACKHOLE.filename] and progress == [1]

    with pytest.raises(DownloadError, match="SHA256"):
        install_helpers([BLACKHOLE], fetch=lambda spec, path, report, cancel: "0" * 64)
    assert installed == [BLACKHOLE.filename]  # nothing installed from a bad file
