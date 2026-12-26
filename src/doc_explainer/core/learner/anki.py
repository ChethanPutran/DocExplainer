"""Concepts as a text file that Anki imports by itself (docs/design/d13-daily-review.md, section 6)."""
from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from typing import Sequence

_HEADER = "#separator:tab\n#html:false\n#notetype:Basic\n#guid column:1\n#tags column:4\n"


@dataclass(frozen=True)
class Card:
    key: str                # the same for the same concept every time, so that a second import updates the card
    front: str
    back: str
    tag: str


def to_text(cards: Sequence[Card]) -> str:
    out = io.StringIO()
    rows = csv.writer(out, delimiter="\t", lineterminator="\n")         # quotes what contains tabs, quotes or line breaks, as Anki reads it
    for c in cards:
        guid = hashlib.sha256(f"doc-explainer\n{c.key}".encode()).hexdigest()[:20]
        rows.writerow((guid, c.front, c.back, re.sub(r"[\s\"]+", "-", c.tag.strip())))      # (a space would begin another tag)
    return _HEADER + out.getvalue()
