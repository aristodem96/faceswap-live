from __future__ import annotations

import pytest

from faceswap.core.models import default_models_dir


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if (default_models_dir() / "buffalo_l" / "det_10g.onnx").is_file():
        return
    skip = pytest.mark.skip(reason="models not downloaded (scripts/download_models.py)")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)
