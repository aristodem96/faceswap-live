"""Helper apps for calls (M14, DECISIONS D51): BlackHole 2ch (virtual microphone) and OBS Studio
(virtual camera). Offered for download + install only after the user agrees in a dialog that
shows the file, source, size and license (same rule as for models).

- BlackHole: a signed .pkg (~100 KB). Installed with macOS's own administrator prompt
  (`osascript … with administrator privileges`: the app never sees the password), then the audio
  service is restarted so the device appears without restarting the Mac.
- OBS Studio: a .dmg (~210 MB); OBS.app is copied to /Applications. Its virtual camera is a
  system extension that macOS lets only the user approve: the app then opens OBS and explains
  the clicks ("Start Virtual Camera" once, allow the extension).

Both downloads are SHA256-pinned (values from the Homebrew casks, checked on the real files).
"""

from __future__ import annotations

import logging
import shlex
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from faceswap.core.errors import FaceSwapError
from faceswap.core.model_catalog import DownloadCancelled, DownloadError, ModelSpec, download

logger = logging.getLogger(__name__)

Runner = Callable[..., subprocess.CompletedProcess[str]]

BLACKHOLE = ModelSpec(
    name="blackhole_2ch",
    url="https://existential.audio/downloads/BlackHole2ch-0.7.1.pkg",
    size=103_021,
    sha256="57b540f27a3e29c37e310e01bee0fdfab76733087e47f997ef9dccf851400dcf",
    kind="pkg",
    expected_files=(),
    license="BlackHole (Existential Audio): GPL-3.0, free",
    description="Virtual microphone: call apps hear your changed voice through it. Installing "
    "asks for your Mac password (macOS's own dialog).",
    title="BlackHole 2ch 0.7.1",
)
OBS = ModelSpec(
    name="obs_studio",
    url="https://cdn-fastly.obsproject.com/downloads/obs-studio-33.0.3-macos-apple.dmg",
    size=209_590_030,
    sha256="92212873b6f84c54285203cac3f846590ac00dfad76b312cf266100ff5edf0c8",
    kind="dmg",
    expected_files=(),
    license="OBS Studio: GPL-2.0, free",
    description="Its virtual camera sends the swapped picture to call apps. After installing, "
    "open OBS once, click 'Start Virtual Camera' and allow the extension.",
    title="OBS Studio 33.0.3",
)

BLACKHOLE_DRIVER = Path("/Library/Audio/Plug-Ins/HAL/BlackHole2ch.driver")
APPLICATIONS = Path("/Applications")
OBS_APP = "OBS.app"
ADMIN_CANCELLED = "-128"  # osascript error number when the user cancels the password dialog


class HelperInstallError(FaceSwapError):
    """A helper app could not be installed."""


def blackhole_installed(driver: Path = BLACKHOLE_DRIVER) -> bool:
    """The driver is on disk (the device may still need the audio service restarted)."""
    return driver.is_dir()


def obs_installed(
    applications: Sequence[Path] = (APPLICATIONS, Path.home() / "Applications"),
) -> bool:
    return any((folder / OBS_APP).is_dir() for folder in applications)


def _applescript_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def run_as_admin(script: str, prompt: str, run: Runner = subprocess.run) -> None:
    """Run a shell script as root behind macOS's administrator password dialog."""
    apple = (
        f"do shell script {_applescript_string(script)} with prompt "
        f"{_applescript_string(prompt)} with administrator privileges"
    )
    result = run(["/usr/bin/osascript", "-e", apple], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        error = (result.stderr or "").strip()
        if ADMIN_CANCELLED in error:
            raise DownloadCancelled("Installation cancelled (no administrator password)")
        raise HelperInstallError(f"Installation failed: {error or 'unknown error'}")


def install_blackhole_pkg(pkg: Path, run: Runner = subprocess.run) -> None:
    """Install the .pkg, then restart coreaudiod so the device shows up without a reboot."""
    script = (
        f"/usr/sbin/installer -pkg {shlex.quote(str(pkg))} -target / && "
        "(/bin/launchctl kickstart -k system/com.apple.audio.coreaudiod || "
        "/usr/bin/killall coreaudiod)"
    )
    run_as_admin(script, "FaceSwap Live wants to install BlackHole 2ch (virtual microphone).", run)


def install_obs_dmg(
    dmg: Path, applications: Path = APPLICATIONS, run: Runner = subprocess.run
) -> Path:
    """Copy OBS.app from the disk image to `applications`. Returns the installed app path."""
    target = applications / OBS_APP
    with tempfile.TemporaryDirectory(prefix="obs-dmg-") as mount:
        attach = ["/usr/bin/hdiutil", "attach", "-nobrowse", "-readonly", "-noautoopen"]
        result = run([*attach, "-mountpoint", mount, str(dmg)], capture_output=True, text=True)
        if result.returncode != 0:
            raise HelperInstallError(f"Cannot open the OBS disk image: {result.stderr.strip()}")
        try:
            source = Path(mount) / OBS_APP
            if not source.is_dir():
                raise HelperInstallError("OBS.app not found in the disk image")
            copy = run(["/usr/bin/ditto", str(source), str(target)], capture_output=True, text=True)
            if copy.returncode != 0:  # /Applications not writable for this user
                run_as_admin(
                    f"/usr/bin/ditto {shlex.quote(str(source))} {shlex.quote(str(target))}",
                    "FaceSwap Live wants to copy OBS Studio to Applications.",
                    run,
                )
        finally:
            detach = run(["/usr/bin/hdiutil", "detach", mount, "-quiet"], capture_output=True)
            if detach.returncode != 0:
                run(["/usr/bin/hdiutil", "detach", mount, "-force", "-quiet"], capture_output=True)
    return target


def install_helpers(
    specs: Iterable[ModelSpec],
    _models_dir: Path | None = None,
    progress: Callable[[ModelSpec, int, int], None] | None = None,
    cancel: threading.Event | None = None,
    *,
    run: Runner = subprocess.run,
    fetch: Callable[..., str] = download,
) -> None:
    """Download (SHA256-checked) and install each helper app. Same signature as
    core.model_catalog.install_all, so the model download dialog can run it."""
    for spec in specs:
        with tempfile.TemporaryDirectory(prefix="faceswap-helper-") as tmp:
            path = Path(tmp) / spec.filename
            report = (lambda d, t, s=spec: progress(s, d, t)) if progress else None
            digest = fetch(spec, path, report, cancel)
            if spec.sha256 is not None and digest != spec.sha256:
                raise DownloadError(f"{spec.title}: SHA256 mismatch (file corrupted or replaced)")
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled(f"Installation of {spec.title} cancelled")
            if spec.kind == "pkg":
                install_blackhole_pkg(path, run)
            elif spec.kind == "dmg":
                install_obs_dmg(path, run=run)
            else:
                raise HelperInstallError(f"Unknown helper kind: {spec.kind}")
            logger.info("Installed %s", spec.title)


def refresh_audio_devices(
    found: Callable[[], bool], timeout_s: float = 6.0, poll_s: float = 0.5
) -> bool:
    """PortAudio keeps the device list from its start: re-initialize it until `found()` (e.g.
    BlackHole is listed) or the timeout. Only while no stream of this app is open."""
    import sounddevice as sd

    deadline = time.monotonic() + timeout_s
    while True:
        # sounddevice has no public "rescan"; re-initializing PortAudio through these private
        # functions is the known workaround (checked present in sounddevice 0.5.6).
        sd._terminate()
        sd._initialize()
        if found() or time.monotonic() >= deadline:
            return found()
        time.sleep(poll_s)


def open_obs(run: Runner = subprocess.run) -> None:
    run(["/usr/bin/open", "-a", "OBS"], capture_output=True, text=True)


OBS_FIRST_RUN = """OBS Studio is installed. One-time setup of its virtual camera:

  1. In OBS (opening now) click "Start Virtual Camera" (bottom right).
  2. macOS asks to allow the OBS system extension: System Settings → General →
     Login Items & Extensions → Camera Extensions → enable OBS. Restart the Mac if asked.
  3. Click "Stop Virtual Camera" and quit OBS: it does not need to run.

Then tick "Virtual camera" here and pick "OBS Virtual Camera" in the call app."""


def _virtual_mic_listed() -> bool:
    from faceswap.core.voice import find_virtual_mic, list_audio_devices

    return find_virtual_mic(list_audio_devices()) is not None


@dataclass(frozen=True, slots=True)
class HelperApps:
    """What the window uses to check / install the helper apps (fakes in tests)."""

    blackhole_installed: Callable[[], bool] = blackhole_installed
    obs_installed: Callable[[], bool] = obs_installed
    installer: Callable[..., None] = install_helpers
    refresh_audio: Callable[[], bool] = lambda: refresh_audio_devices(_virtual_mic_listed)
    open_obs: Callable[[], None] = open_obs
