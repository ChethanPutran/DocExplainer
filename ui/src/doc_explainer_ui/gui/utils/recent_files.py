"""Recently opened files, and which local file each server document came from.

Stored in one small JSON file: ``{"documents": [paths, newest first], "library": {doc_id: path}}``. The second part is
what lets the Library reopen a document: the server keeps the processed data, not a copy a viewer can show.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class RecentFiles:
    def __init__(self, file: Path, limit: int = 10):
        self.file, self.limit = Path(file), max(1, int(limit))
        self._paths: List[str] = []
        self._by_doc: Dict[str, str] = {}
        self._modes: Dict[str, str] = {}       # path -> the reading mode chosen for it
        self._levels: Dict[str, str] = {}      # doc id -> the explanation level chosen for it
        self._read: Dict[str, List[int]] = {}  # path -> [page the reader has read to, pages]
        self._open: List[dict] = []            # the tabs, in order: {"path", "place"}
        self._front = ""                       # the path of the tab in front
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        try:
            data = json.loads(self.file.read_text(encoding="utf-8"))
            self._paths = [p for p in data.get("documents", []) if isinstance(p, str)]
            self._by_doc = {k: v for k, v in (data.get("library") or {}).items() if isinstance(v, str)}
            self._modes = {k: v for k, v in (data.get("modes") or {}).items() if isinstance(v, str)}
            self._levels = {k: v for k, v in (data.get("levels") or {}).items() if isinstance(v, str)}
            self._read = {k: [int(n) for n in v] for k, v in (data.get("read") or {}).items() if isinstance(v, list) and len(v) == 2}
            tabs = data.get("open") or {}
            self._open = [{"path": t["path"], "place": t.get("place") or []} for t in tabs.get("tabs", []) if isinstance(t.get("path"), str)]
            self._front = str(tabs.get("front") or "")
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001 - a damaged list must never stop the app
            logger.warning("Could not read the recent files list: %s", e)

    def _save(self) -> None:
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps({"documents": self._paths, "library": self._by_doc, "modes": self._modes,
                                             "levels": self._levels, "read": self._read, "open": {"tabs": self._open, "front": self._front}}, indent=2), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not save the recent files list: %s", e)

    # ------------------------------------------------------------------ recent list
    def add(self, path: str) -> None:
        """Newest first; opening a file again moves it to the top instead of adding a copy."""
        path = os.path.abspath(path)
        self._paths = [path] + [p for p in self._paths if p != path]
        self._paths = self._paths[: self.limit]
        self._save()

    def paths(self, existing_only: bool = True) -> List[str]:
        return [p for p in self._paths if not existing_only or os.path.exists(p)]

    def remove(self, path: str) -> None:
        self._paths = [p for p in self._paths if p != path]
        self._save()

    def clear(self) -> None:
        self._paths = []
        self._save()

    # ------------------------------------------------------------------ reading mode per file
    def mode_for(self, path: str) -> Optional[str]:
        return self._modes.get(os.path.abspath(path))

    def set_mode(self, path: str, mode: Optional[str]) -> None:
        path = os.path.abspath(path)
        if mode:
            self._modes[path] = mode
        else:
            self._modes.pop(path, None)
        self._save()

    # ------------------------------------------------------------------ how far each file was read (the ribbon)
    def read_to(self, path: Optional[str]) -> Tuple[int, int]:
        """(page, pages); (0, 0) = not known."""
        page, pages = self._read.get(os.path.abspath(path), (0, 0)) if path else (0, 0)
        return page, pages

    def set_read_to(self, path: str, page: int, pages: int) -> None:
        path = os.path.abspath(path)
        if self._read.get(path) != [page, pages]:
            self._read[path] = [page, pages]
            self._save()

    # ------------------------------------------------------------------ the tabs, to open them again next time
    def set_open(self, tabs: List[Tuple[str, tuple]], front: str) -> None:
        """``tabs``: (path, place in it). Called often: writes only when something changed."""
        now = [{"path": os.path.abspath(path), "place": list(place)} for path, place in tabs]
        front = os.path.abspath(front) if front else ""
        if (now, front) != (self._open, self._front):
            self._open, self._front = now, front
            self._save()

    def open_tabs(self) -> Tuple[List[Tuple[str, tuple]], str]:
        """The tabs that were open, without files that are gone, and the one that was in front."""
        return [(t["path"], tuple(t["place"])) for t in self._open if os.path.exists(t["path"])], self._front

    # ------------------------------------------------------------------ explanation level per document
    def level_for(self, doc_id: str) -> Optional[str]:
        return self._levels.get(str(doc_id))

    def set_level(self, doc_id: str, level: str) -> None:
        self._levels[str(doc_id)] = level
        self._save()

    # ------------------------------------------------------------------ library links
    def link(self, doc_id: str, path: str) -> None:
        self._by_doc[str(doc_id)] = os.path.abspath(path)
        self._save()

    def path_for(self, doc_id: str) -> Optional[str]:
        path = self._by_doc.get(str(doc_id))
        return path if path and os.path.exists(path) else None

    def links(self) -> Dict[str, str]:
        """Document id -> file, also of files that are gone."""
        return dict(self._by_doc)

    def linked_paths(self) -> List[str]:
        return list(self._by_doc.values())

    def forget_document(self, doc_id: str) -> None:
        self._levels.pop(str(doc_id), None)
        path = self._by_doc.pop(str(doc_id), None)
        if path:
            self._read.pop(path, None)
            self._paths = [p for p in self._paths if p != path]
        self._save()
