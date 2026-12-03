# PyInstaller spec for FaceSwap Live.app (DECISIONS D46). Build with: uv run python scripts/build_app.py
# ruff: noqa
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

from faceswap import __version__

ROOT = Path(SPECPATH).parent
ICON = os.environ.get("FACESWAP_ICON", str(ROOT / "build" / "icon.icns"))

# Qt modules / big packages the app never imports (keeps the bundle small).
EXCLUDES = [
    "tkinter",
    "matplotlib",
    "IPython",
    "pytest",
    "mypy",
    "ruff",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtPdf",
    "PySide6.QtMultimedia",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtDesigner",
    "PySide6.QtBluetooth",
    "PySide6.QtLocation",
    "PySide6.QtPositioning",
    "PySide6.QtSerialPort",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtTextToSpeech",
    "PySide6.QtWebSockets",
    "PySide6.QtHttpServer",
    "PySide6.QtSpatialAudio",
]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    datas=collect_data_files("insightface"),
    hiddenimports=[],
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FaceSwap Live",
    console=False,
    target_arch="arm64",
    codesign_identity=None,  # ad-hoc signature (no Apple Developer ID)
    icon=ICON,
)
coll = COLLECT(exe, a.binaries, a.datas, name="FaceSwap Live")
app = BUNDLE(
    coll,
    name="FaceSwap Live.app",
    icon=ICON,
    bundle_identifier="local.faceswaplive",
    version=__version__,
    info_plist={
        "CFBundleDisplayName": "FaceSwap Live",
        "CFBundleShortVersionString": __version__,
        "CFBundleVersion": __version__,
        "LSMinimumSystemVersion": "13.0",
        "LSApplicationCategoryType": "public.app-category.video",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": "FaceSwap Live replaces your face in the camera picture.",
        "NSMicrophoneUsageDescription": "FaceSwap Live records your voice with the video and can change it for calls.",
    },
)
