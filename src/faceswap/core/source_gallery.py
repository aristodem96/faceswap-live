"""Source gallery (M6): the loaded source faces in display order and which one is selected.

Pure Python, no Qt. Each SourceFace already holds its ArcFace embedding (computed once when the
photo was loaded), so switching faces is just a reference change in the pipeline settings.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from faceswap.core.source_faces import SourceFace

HOTKEY_SLOTS = 9  # keys 1-9 select the first nine faces
# ArcFace cosine similarity from which two photos count as the same person (D59). Photos of one
# person score ~0.5-0.8, different people usually < 0.3; kept high so look-alikes don't merge.
SAME_PERSON = 0.5


def _key(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


class SourceGallery:
    def __init__(self) -> None:
        self._items: list[SourceFace] = []
        self._selected: int | None = None

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> tuple[SourceFace, ...]:
        return tuple(self._items)

    @property
    def selected_index(self) -> int | None:
        return self._selected

    @property
    def selected(self) -> SourceFace | None:
        return None if self._selected is None else self._items[self._selected]

    def index_of(self, path: Path) -> int | None:
        key = _key(path)
        return next((i for i, s in enumerate(self._items) if _key(s.path) == key), None)

    def add(self, source: SourceFace) -> int:
        """Append (or replace the entry with the same photo path); returns its index.
        The first face added becomes selected."""
        index = self.index_of(source.path)
        if index is None:
            self._items.append(source)
            index = len(self._items) - 1
        else:
            self._items[index] = source
        if self._selected is None:
            self._selected = index
        return index

    def select(self, index: int) -> bool:
        """Select by index; False (selection unchanged) if out of range."""
        if not 0 <= index < len(self._items):
            return False
        self._selected = index
        return True

    def remove(self, index: int) -> SourceFace | None:
        """Remove by index. The selection stays on the same face, or moves to the neighbour
        (the next one, else the previous one) when the selected face is removed."""
        if not 0 <= index < len(self._items):
            return None
        removed = self._items.pop(index)
        if self._selected is not None:
            if not self._items:
                self._selected = None
            elif index < self._selected or self._selected >= len(self._items):
                self._selected -= 1
        return removed

    def same_person(self, index: int) -> list[int]:
        """Indices of the photos of the same person as photo `index` (itself included)."""
        if not 0 <= index < len(self._items):
            return []
        ref = self._items[index].embedding
        return [
            i
            for i, s in enumerate(self._items)
            if i == index or float(np.dot(ref, s.embedding)) >= SAME_PERSON
        ]

    def identity(self, *, combine: bool = True) -> SourceFace | None:
        """The selected face for the swap. With `combine`, its embedding is the average over all
        photos of the same person: one photo carries its angle, light and expression, the
        average is closer to the person (as FaceFusion does with several source photos)."""
        source = self.selected
        if source is None or self._selected is None or not combine:
            return source
        group = self.same_person(self._selected)
        if len(group) < 2:
            return source
        mean = np.mean([self._items[i].embedding for i in group], axis=0)
        embedding = (mean / max(float(np.linalg.norm(mean)), 1e-12)).astype(np.float32)
        return dataclasses.replace(source, embedding=embedding)

    def paths(self) -> list[str]:
        return [str(s.path) for s in self._items]
