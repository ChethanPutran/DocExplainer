"""Answers in another language than the document (docs/design/d04-explanation-levels.md, "Language of the answers")."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Set

_NO_SPACES = ((0x0E00, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF), (0x3040, 0x30FF), (0x3400, 0x9FFF), (0xAC00, 0xD7AF))    # Thai to Korean
_NOT_WORDS = re.compile(r"```.*?```|\$\$.*?\$\$|\$[^$\n]*\$", re.S)            # diagrams and equations
OF_ANSWERS = 0.2                # an explanation in other words shares less with a short paper (measured: 0.28 and more; other languages: 0.06)
LONGER = 4                      # bytes: "the" is no evidence for a language, a word of two Chinese signs is


def is_language(name: str) -> bool:
    """Whether this can go into a prompt as the name of a language: letters (with their vowel signs), single spaces and hyphens."""
    return all(part and all(unicodedata.category(c)[0] in "LM" for c in part) for part in re.split(r"[ \-]", name)) if name else True


def words(text: str) -> List[str]:
    """In small letters. Scripts without spaces give pairs of signs. (``\\w`` would cut the words of Hindi at each vowel sign.)"""
    out: List[str] = []
    for word in "".join(c if unicodedata.category(c)[0] in "LM" else " " for c in unicodedata.normalize("NFKC", text).casefold()).split():
        if any(low <= ord(c) <= high for c in word for low, high in _NO_SPACES):
            out += [word[i:i + 2] for i in range(max(1, len(word) - 1))]
        else:
            out.append(word)
    return out


def vocabulary(texts: Iterable[str]) -> Set[str]:
    return {w for t in texts if t for w in words(t)}


def is_foreign(text: str, known: Set[str], share: float = 0.5) -> bool:
    """Whether less than this share of the longer words of ``text`` occur in the document: then it is in another language."""
    longer = [w for w in words(_NOT_WORDS.sub(" ", text)) if len(w.encode()) >= LONGER]
    return sum(w in known for w in longer) < share * len(longer)
