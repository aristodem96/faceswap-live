"""Environment sanity check for FaceSwap Live (no downloads, no camera access).

Checks Python version and architecture, key package versions, OpenCV AVFoundation support and
that onnxruntime's CoreML execution provider is available *and actually runs* a tiny in-memory
ONNX model.

Usage: uv run python scripts/check_env.py
Exit code: 0 if all required checks pass, 1 otherwise.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

COREML = "CoreMLExecutionProvider"
CPU = "CPUExecutionProvider"
PACKAGES = (
    "numpy",
    "opencv-python",
    "onnxruntime",
    "onnx",
    "insightface",
    "PySide6",
    "pyvirtualcam",
)


@dataclass
class Result:
    name: str
    ok: bool
    detail: str
    required: bool = True


def check_python() -> Result:
    v = sys.version_info
    return Result("Python 3.11", (v.major, v.minor) == (3, 11), platform.python_version())


def check_arch() -> Result:
    machine = platform.machine()
    return Result(
        "arm64 (no Rosetta)", machine == "arm64", f"{machine}, macOS {platform.mac_ver()[0]}"
    )


def check_packages() -> list[Result]:
    results = []
    for pkg in PACKAGES:
        try:
            version = importlib.metadata.version(pkg)
            results.append(Result(f"package {pkg}", True, version))
        except importlib.metadata.PackageNotFoundError:
            results.append(Result(f"package {pkg}", False, "not installed"))
    return results


def check_opencv_avfoundation() -> Result:
    import cv2

    backends = [
        cv2.videoio_registry.getBackendName(b) for b in cv2.videoio_registry.getCameraBackends()
    ]
    ok = "AVFOUNDATION" in backends
    return Result("OpenCV camera backend AVFoundation", ok, ", ".join(backends) or "none")


def check_qt() -> Result:
    from PySide6 import QtCore

    return Result("PySide6 / Qt", True, f"Qt {QtCore.qVersion()}")


def _tiny_conv_model() -> bytes:
    """Conv(3->8, 3x3) + Relu on 1x3x128x128, built in memory."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weight = numpy_helper.from_array(rng.standard_normal((8, 3, 3, 3)).astype(np.float32), "W")
    bias = numpy_helper.from_array(np.zeros(8, dtype=np.float32), "B")
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "W", "B"], ["c"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c"], ["y"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 128, 128])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 128, 128])],
        initializer=[weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


def check_onnxruntime() -> list[Result]:
    import numpy as np
    import onnxruntime as ort

    available = ort.get_available_providers()
    results = [
        Result("onnxruntime CoreML provider available", COREML in available, ", ".join(available))
    ]
    if COREML not in available:
        return results

    session = ort.InferenceSession(_tiny_conv_model(), providers=[COREML, CPU])
    used = session.get_providers()
    x = np.random.default_rng(1).standard_normal((1, 3, 128, 128)).astype(np.float32)
    session.run(None, {"x": x})  # warm-up (CoreML compiles on first run)
    t0 = time.perf_counter()
    (y_coreml,) = session.run(None, {"x": x})
    dt_ms = (time.perf_counter() - t0) * 1000

    cpu_session = ort.InferenceSession(_tiny_conv_model(), providers=[CPU])
    (y_cpu,) = cpu_session.run(None, {"x": x})
    # CoreML may compute in reduced precision (FP16), so compare relative to output magnitude.
    rel_diff = float(np.abs(y_coreml - y_cpu).max() / max(float(np.abs(y_cpu).max()), 1e-6))

    results.append(
        Result(
            "CoreML session runs a test model",
            used[0] == COREML and rel_diff < 1e-2,
            f"session providers={used}, warm run {dt_ms:.2f} ms, "
            f"max relative |CoreML-CPU| = {rel_diff:.1e}",
        )
    )
    return results


def _safe(name: str, fn: Callable[[], Result | list[Result]]) -> list[Result]:
    try:
        out = fn()
    except Exception as exc:  # report any failure as a failed check instead of crashing
        return [Result(name, False, f"{type(exc).__name__}: {exc}")]
    return out if isinstance(out, list) else [out]


def main() -> int:
    results: list[Result] = []
    results += _safe("Python", check_python)
    results += _safe("arch", check_arch)
    results += _safe("packages", check_packages)
    results += _safe("OpenCV", check_opencv_avfoundation)
    results += _safe("Qt", check_qt)
    results += _safe("onnxruntime", check_onnxruntime)

    width = max(len(r.name) for r in results)
    for r in results:
        mark = "OK  " if r.ok else ("FAIL" if r.required else "WARN")
        print(f"[{mark}] {r.name:<{width}}  {r.detail}")

    failed = [r for r in results if r.required and not r.ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
