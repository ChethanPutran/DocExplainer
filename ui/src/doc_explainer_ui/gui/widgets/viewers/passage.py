"""Finds a passage of the document in the text a viewer shows. Only letters and digits are compared: the service and the viewer
extract the text differently (spaces, hyphens at line ends, markup). The page script of ``web_viewer.py`` does the same."""
from __future__ import annotations

import unicodedata
from typing import List, NamedTuple, Optional, Tuple

ANCHOR = 30                 # letters of the beginning and of the end that are enough to know a passage by
SHORTEST = 12               # fewer letters than this can stand anywhere
Range = Tuple[int, int]


class Found(NamedTuple):
    passage: Optional[Range]        # start and end in the text
    sentence: Optional[Range]
    complete: bool = True           # False: only the beginning of the passage, or only its sentence, is there


def _letters(text: str) -> Tuple[str, List[int]]:
    """The letters and digits, and where in ``text`` each one is."""
    out, places = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).lower():
            if c.isalnum():
                out.append(c)
                places.append(i)
    return "".join(out), places


def _locate(text: str, wanted: str) -> Optional[Tuple[int, int, bool]]:
    """Start, end, and whether both are certain."""
    if len(wanted) < SHORTEST:
        return None
    at = text.find(wanted)
    if at >= 0:
        return at, at + len(wanted), True
    if len(wanted) < 2 * ANCHOR:
        return None
    start = text.find(wanted[:ANCHOR])                         # something in the middle differs: a page break, an equation
    end = text.find(wanted[-ANCHOR:], max(start, 0))
    if start >= 0 and end >= 0 and end + ANCHOR - start <= 1.5 * len(wanted) + 200:
        return start, end + ANCHOR, True
    if start >= 0:
        return start, min(len(text), start + len(wanted)), False
    return None


def find_passage(text: str, passage: str, sentence: str) -> Optional[Found]:
    letters, places = _letters(text)

    def back(found, offset: int = 0) -> Optional[Range]:
        return (places[offset + found[0]], places[offset + found[1] - 1] + 1) if found else None

    whole, part = _locate(letters, _letters(passage)[0]), _letters(sentence)[0]
    if whole is None:
        alone = _locate(letters, part)
        return Found(None, back(alone), False) if alone else None
    inside = letters[whole[0]:whole[1]]
    at = inside.find(part) if part else -1                     # (inside its paragraph a short sentence is no risk)
    return Found(back(whole), back((at, at + len(part)) if at >= 0 else _locate(inside, part), whole[0]), whole[2])
