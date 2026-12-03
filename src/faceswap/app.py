"""Application entry point: wires config, core pipeline and the Qt window."""

from __future__ import annotations

import logging

from faceswap import __version__
from faceswap.config import AppConfig, default_config_path

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    configure_logging()
    config = AppConfig.load(default_config_path())
    logger.info("FaceSwap Live %s, camera index %d", __version__, config.camera_index)
    # The Qt window arrives in M1.
    logger.info("UI is not implemented yet (milestone M1).")
    return 0
