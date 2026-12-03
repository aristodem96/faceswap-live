from __future__ import annotations

from pathlib import Path

import numpy as np

from faceswap.core.source_faces import SourceFace
from faceswap.core.source_gallery import SourceGallery


def face(path: str | Path) -> SourceFace:
    return SourceFace(
        path=Path(path),
        embedding=np.zeros(512, np.float32),
        thumbnail=np.zeros((96, 96, 3), np.uint8),
        faces_in_photo=1,
    )


def gallery(tmp_path: Path, n: int) -> SourceGallery:
    g = SourceGallery()
    for i in range(n):
        g.add(face(tmp_path / f"{i}.png"))
    return g


def test_first_added_is_selected(tmp_path: Path) -> None:
    g = SourceGallery()
    assert g.selected is None and g.selected_index is None
    assert g.add(face(tmp_path / "a.png")) == 0
    assert g.add(face(tmp_path / "b.png")) == 1
    assert g.selected_index == 0 and len(g) == 2
    assert g.paths() == [str(tmp_path / "a.png"), str(tmp_path / "b.png")]


def test_same_photo_is_replaced_not_duplicated(tmp_path: Path) -> None:
    g = gallery(tmp_path, 2)
    newer = face(tmp_path / "sub" / ".." / "1.png")  # same file, different spelling
    assert g.add(newer) == 1 and len(g) == 2 and g.items[1] is newer


def test_select_out_of_range_keeps_selection(tmp_path: Path) -> None:
    g = gallery(tmp_path, 3)
    assert g.select(2) and g.selected is g.items[2]
    assert not g.select(3) and not g.select(-1)
    assert g.selected_index == 2


def test_remove_keeps_or_moves_selection(tmp_path: Path) -> None:
    g = gallery(tmp_path, 4)  # 0 1 2 3
    g.select(2)
    kept = g.selected
    g.remove(0)  # before the selection → same face stays selected
    assert g.selected is kept and g.selected_index == 1
    g.remove(3)  # out of range → nothing
    g.remove(1)  # the selected one → the next face
    assert g.selected is not None and g.selected.path.name == "3.png"
    g.remove(1)  # the selected last one → the previous face
    assert g.selected is not None and g.selected.path.name == "1.png"
    g.remove(0)
    assert g.selected is None and len(g) == 0
