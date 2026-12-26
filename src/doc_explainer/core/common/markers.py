"""The markers a model puts behind a statement (``[[P3]]``, ``[P3, P4]``) to say which passage it rests on."""
from __future__ import annotations

import re
from typing import List, Tuple

_MARKER = re.compile(r"[ \t]*\[{1,2}\s*(P\s?\d+(?:\s*[,;]\s*P?\s?\d+)*)(?:,\s*page\s*\d+)?\s*\]{1,2}")
_BEGUN = re.compile(r"[ \t]*(?:\[{1,2}\s*(?:P[^\[\]\n]{0,40}\]?)?)?$")        # the end of the text may be the start of a marker


class MarkerFilter:
    """Takes markers out of a text that arrives in pieces. ``found``: (position in the text without markers, passage number)."""

    def __init__(self):
        self._buf, self._length = "", 0
        self.found: List[Tuple[int, int]] = []

    def feed(self, piece: str) -> str:
        self._buf += piece
        out = self._take_markers()
        begun = _BEGUN.search(self._buf).start()
        out, self._buf = out + self._buf[:begun], self._buf[begun:]
        self._length += begun
        return out

    def finish(self) -> str:
        out = self._take_markers(last=True) + self._buf
        self._length += len(self._buf)
        self._buf = ""
        return out

    def _take_markers(self, last: bool = False) -> str:
        """Release everything up to the last complete marker, without the markers."""
        out = ""
        while True:
            m = _MARKER.search(self._buf)
            if m is None or (not last and m.end() == len(self._buf) and not m.group(0).endswith("]]")):    # "[[P3]": one more may come
                return out
            out += self._buf[:m.start()]
            self._length += m.start()
            self.found += [(self._length, int(n)) for n in re.findall(r"\d+", m.group(1))]
            self._buf = self._buf[m.end():]
