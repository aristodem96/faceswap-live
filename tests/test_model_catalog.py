from __future__ import annotations

import hashlib
import threading
import zipfile
from pathlib import Path

import pytest

from faceswap.core.model_catalog import (
    INSWAPPER_FP16,
    INSWAPPER_FP32,
    MANIFEST,
    DownloadCancelled,
    DownloadError,
    ModelSpec,
    install,
    install_all,
    is_installed,
    missing_required,
)


def local_spec(tmp_path: Path, payload: bytes, *, kind: str = "file", name: str = "toy",
               sha: str | None = "auto", filename: str = "toy.onnx") -> ModelSpec:  # fmt: skip
    src = tmp_path / "server" / filename
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest() if sha == "auto" else sha
    expected = (filename,) if kind == "file" else (f"{name}/a.onnx",)
    return ModelSpec(name, src.as_uri(), len(payload), digest, kind, expected, "test license")


def test_missing_required(tmp_path: Path) -> None:
    assert [s.name for s in missing_required(tmp_path)] == ["buffalo_l", "hyperswap_1a_256"]
    for f in MANIFEST["buffalo_l"].expected_files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    (tmp_path / INSWAPPER_FP16).write_bytes(b"x")  # any swap model is enough (inswapper FP16)
    assert missing_required(tmp_path) == []


def test_install_file_verifies_and_reports_progress(tmp_path: Path) -> None:
    spec = local_spec(tmp_path, b"model-bytes" * 1000)
    models = tmp_path / "models"
    seen: list[tuple[int, int]] = []
    digest = install(spec, models, lambda done, total: seen.append((done, total)))
    assert digest == spec.sha256 and is_installed(spec, models)
    assert seen[-1] == (spec.size, spec.size)
    assert not any(p.name.startswith(".download-") for p in models.iterdir())


def test_install_rejects_bad_hash_and_size(tmp_path: Path) -> None:
    models = tmp_path / "models"
    with pytest.raises(DownloadError, match="SHA256"):
        install(local_spec(tmp_path, b"abc", sha="0" * 64), models)
    spec = local_spec(tmp_path, b"abc")
    wrong_size = ModelSpec(spec.name, spec.url, 99, None, "file", spec.expected_files, "")
    with pytest.raises(DownloadError, match="expected 99"):
        install(wrong_size, models)
    assert not is_installed(spec, models)


def test_install_can_be_cancelled(tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DownloadCancelled):
        install(local_spec(tmp_path, b"x" * 10), tmp_path / "models", cancel=cancel)


def test_install_zip_and_refuse_zip_slip(tmp_path: Path) -> None:
    archive = tmp_path / "pack.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("pack/a.onnx", b"a")
    spec = local_spec(tmp_path, archive.read_bytes(), kind="zip", name="pack", filename="p.zip")
    models = tmp_path / "models"
    install(spec, models)
    assert (models / "pack" / "a.onnx").read_bytes() == b"a"

    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.onnx", b"x")
    bad = local_spec(tmp_path, evil.read_bytes(), kind="zip", name="evil", filename="e.zip")
    with pytest.raises(DownloadError, match="unsafe"):
        install(bad, models)
    assert not (tmp_path / "escape.onnx").exists()


def test_install_all_skips_installed(tmp_path: Path) -> None:
    a = local_spec(tmp_path, b"aaa", name="a", filename="a.onnx")
    b = local_spec(tmp_path, b"bbbb", name="b", filename="b.onnx")
    models = tmp_path / "models"
    install(a, models)
    seen: list[str] = []
    install_all([a, b], models, lambda spec, done, total: seen.append(spec.name))
    assert set(seen) == {"b"} and is_installed(b, models)


def test_manifest_names_match_enhancer_ids() -> None:
    from faceswap.core.enhancer import ENHANCERS

    for info in ENHANCERS:
        assert info.file in MANIFEST[info.id].expected_files
    assert MANIFEST["inswapper_128"].expected_files == (INSWAPPER_FP32,)


def test_downloads_use_certifi_not_the_python_installer_certificates() -> None:
    import certifi

    from faceswap.core.model_catalog import ssl_context

    ctx = ssl_context()
    assert len(ctx.get_ca_certs()) > 50  # loaded from certifi's bundle
    assert certifi.where().endswith("cacert.pem")


def test_download_choices_preselect_only_what_the_app_needs(tmp_path: Path) -> None:
    from faceswap.core.model_catalog import download_choices, selection_problem

    choices = {c.spec.name: c for c in download_choices(tmp_path)}
    assert set(choices) == set(MANIFEST)  # nothing installed: everything offered
    assert choices["buffalo_l"].checked and choices["buffalo_l"].locked
    assert choices["hyperswap_1a_256"].checked and not choices["hyperswap_1a_256"].locked
    assert [n for n, c in choices.items() if c.checked] == ["buffalo_l", "hyperswap_1a_256"]
    assert choices["inswapper_128"].group == "swap" and choices["xseg_1"].group == "optional"
    swap = [c.spec.name for c in download_choices(tmp_path) if c.group == "swap"]
    assert swap == [
        "hyperswap_1a_256",
        "hyperswap_1b_256",
        "hyperswap_1c_256",
        "inswapper_128",
    ]
    groups = [c.group for c in download_choices(tmp_path)]
    assert groups == sorted(groups, key=["required", "swap", "optional"].index)

    assert selection_problem(tmp_path, ["buffalo_l", "inswapper_128"]) == ""
    assert "swap model" in selection_problem(tmp_path, ["buffalo_l", "xseg_1"])
    assert "buffalo_l" in selection_problem(tmp_path, ["hyperswap_1a_256"])

    (tmp_path / INSWAPPER_FP16).write_bytes(b"x")  # has a swap model now
    choices = {c.spec.name: c for c in download_choices(tmp_path)}
    assert not choices["hyperswap_1a_256"].checked  # nothing more is needed for swapping
    assert selection_problem(tmp_path, ["buffalo_l"]) == ""


def test_every_model_explains_itself() -> None:
    for spec in MANIFEST.values():
        assert spec.title and spec.advice, spec.name
    assert {s.name for s in MANIFEST.values() if s.recommended} == {
        "buffalo_l",
        "hyperswap_1a_256",
        "xseg_1",
    }
