"""Application entry point: wires config, core and the Qt window."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import sys

from faceswap import __version__
from faceswap.config import AppConfig, ConfigAutosaver, default_config_path
from faceswap.utils.paths import log_file_path

logger = logging.getLogger(__name__)


LOG_FORMAT = "%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if getattr(sys, "frozen", False):  # the .app has no terminal: also log to a file (D46)
        path = log_file_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(
                logging.handlers.RotatingFileHandler(
                    path, maxBytes=2_000_000, backupCount=2, encoding="utf-8"
                )
            )
        except OSError:
            pass
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S", handlers=handlers)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="faceswap", description="Real-time webcam face swap")
    parser.add_argument("--version", action="version", version=f"FaceSwap Live {__version__}")
    parser.add_argument("--debug", action="store_true", help="verbose logging")
    parser.add_argument(
        "--check-downloads",
        action="store_true",
        help="check that every model URL is reachable over HTTPS (HEAD only, nothing is "
        "downloaded) and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    configure_logging(logging.DEBUG if args.debug else logging.INFO)
    if args.check_downloads:
        from faceswap.core.model_catalog import check_downloads

        return 0 if check_downloads() else 1

    # Heavy imports after arg parsing, so `--version` / `--help` stay instant.
    import cv2
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from faceswap.ui.main_window import MainWindow

    # Probing non-existent camera indices makes OpenCV log warnings; keep only real errors.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

    config_path = default_config_path()
    first_start = not config_path.exists()
    config = AppConfig.load(config_path)
    if first_start:  # base chips / MacBook Air start in the light mode (D44)
        from faceswap.core.model_hub import recommended_mode
        from faceswap.core.system_info import mac_info

        config.performance_mode = recommended_mode(mac_info())
    logger.info("FaceSwap Live %s, config %s", __version__, config_path)
    from faceswap.core.coreml_cache import start_cache_cleanup

    start_cache_cleanup()  # keeps the compiled-model cache small (D62), in the background

    app = QApplication(sys.argv[:1])
    app.setApplicationName("FaceSwap Live")
    window = MainWindow(config)
    window.resize(1100, 720)
    window.show()
    # Save settings shortly after any change, not only on a clean exit (D41).
    autosaver = ConfigAutosaver(config, config_path)
    timer = QTimer()
    timer.timeout.connect(autosaver.maybe_save)
    timer.start(2000)
    exit_code = app.exec()
    timer.stop()
    autosaver.maybe_save()
    return exit_code
