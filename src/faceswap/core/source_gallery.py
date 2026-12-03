"""Source gallery (M6): the loaded source faces in display order and which one is selected.

Pure Python, no Qt. Each SourceFace already holds its ArcFace embedding (computed once when the
photo was loaded), so switching faces is just a reference change in the pipeline settings.
"""

from __future__ import annotations

from pathlib import Path

from faceswap.core.source_faces import SourceFace

HOTKEY_SLOTS = 9  # keys 1-9 select the first nine faces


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

    def paths(self) -> list[str]:
        return [str(s.path) for s in self._items]
