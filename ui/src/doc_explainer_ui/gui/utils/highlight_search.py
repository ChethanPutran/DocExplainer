"""Finds words in the reader's highlights and the notes on them. They are only on this computer and are never sent to the service.

A file of highlights has the hash of its document for a name and does not say where the document is, so the hashes of the files the app knows
are worked out when they are needed, and kept."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)
_WORD = re.compile(r"[^\W_]+")
AROUND = 60                                     # characters before the first word found


def _plain(text: str) -> str:
    """Without accents and capitals, and as long as before: places in it are places in the text."""
    return "".join((unicodedata.normalize("NFKD", c)[0].lower() or c)[0] for c in text)


def matcher(query: str) -> Optional[Callable[[str], List[Tuple[int, int]]]]:
    """The rules of the service (``core/search``): every word, the last one may be unfinished, "words in quotes" stand next to each other.
    The function gives the places in a text, none if a word is missing."""
    pieces, open_end = [], False
    for quoted, word in re.findall(r'"([^"]*)"|([^\s"]+)', query):
        words = _WORD.findall(_plain(quoted or word))
        if words:
            pieces.append(words)
            open_end = not quoted
    if not pieces:
        return None
    open_end = open_end and not query[-1:].isspace() and len(pieces[-1][-1]) > 1

    def find(text: str) -> List[Tuple[int, int]]:
        there = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(_plain(text))]
        places = []
        for n, words in enumerate(pieces):
            last = len(words) - 1
            starts = [i for i in range(len(there) - last)
                      if all(there[i + k][0].startswith(w) if k == last and open_end and n == len(pieces) - 1 else there[i + k][0] == w
                             for k, w in enumerate(words))]
            if not starts:
                return []
            places += [(there[i][1], there[i + last][2]) for i in starts]
        return sorted(set(places))
    return find


def snippet(text: str, marks: List[Tuple[int, int]], most: int = 200) -> Tuple[str, List[Tuple[int, int]]]:
    start = max(0, marks[0][0] - AROUND) if marks and len(text) > most else 0
    end, before, after = min(len(text), start + most), "..." if start else "", "..." if start + most < len(text) else ""
    move = len(before) - start
    return before + text[start:end] + after, [(a + move, b + move) for a, b in marks if a >= start and b <= end]


class HighlightSearch:
    """Used from worker threads."""

    def __init__(self, folder: Path, remembered: Path):
        self.folder, self.remembered = Path(folder), Path(remembered)
        self._lock = threading.Lock()
        try:
            self._hashes: Dict[str, list] = {k: v for k, v in json.loads(self.remembered.read_text(encoding="utf-8")).items() if len(v) == 3}
        except (OSError, ValueError, AttributeError, TypeError):
            self._hashes = {}

    def search(self, query: str, paths: Iterable[str]) -> List[dict]:
        """Newest first. ``path`` is empty when the document is not among ``paths`` (or not there any more)."""
        find = matcher(query)
        if find is None:
            return []
        hits = []
        for file in self.folder.glob("*.json"):
            try:
                items = [i for i in json.loads(file.read_text(encoding="utf-8")) if isinstance(i, dict)]
            except (OSError, ValueError, TypeError):
                continue                                    # (the viewer tells the reader about a damaged file)
            for item in items:
                words, note = " ".join(str(item.get("text") or "").split()), " ".join(str(item.get("note") or "").split())
                text = f"{words} - {note}" if words and note else words or note
                if marks := find(text):
                    piece, marks = snippet(text, marks)
                    hits.append({"file": file.stem, "item": item, "snippet": piece, "marks": marks, "at": item.get("changed_at") or item.get("created_at"),
                                 "page": item["page"] + 1 if isinstance(item.get("page"), int) else None})
        if hits:
            where = self._documents({h["file"] for h in hits}, paths)
            for h in hits:
                h["path"] = where.get(h.pop("file"), "")
        return sorted(hits, key=lambda h: h["at"] or 0, reverse=True)

    def _documents(self, wanted: set, paths: Iterable[str]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        with self._lock:
            before = dict(self._hashes)
            for path in dict.fromkeys(paths):
                try:
                    now = os.stat(path)
                    known = self._hashes.get(path)
                    if known is None or known[:2] != [now.st_mtime_ns, now.st_size]:
                        with open(path, "rb") as f:
                            known = self._hashes[path] = [now.st_mtime_ns, now.st_size, hashlib.file_digest(f, "sha256").hexdigest()[:32]]
                except OSError:
                    continue
                if known[2] in wanted:
                    out.setdefault(known[2], path)
            if self._hashes != before:
                try:
                    self.remembered.parent.mkdir(parents=True, exist_ok=True)
                    self.remembered.write_text(json.dumps(self._hashes), encoding="utf-8")
                except OSError as e:
                    logger.warning("The hashes of the documents could not be kept: %s", e)
        return out
