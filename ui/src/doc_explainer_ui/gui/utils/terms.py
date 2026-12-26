"""Finds the terms of the knowledge graph in the words of a page (docs/design/d18-hover-definitions.md, section 3). No Qt, no requests."""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

AROUND = 4                                          # words to each side of the pointer that can belong to the term
_PAREN = re.compile(r"\s*[(\[].*?[)\]]")
_ARTICLE = re.compile(r"^(the|a|an)\s+", re.I)
_TOKEN = re.compile(r"\w+")
_POSSESSIVE = re.compile(r"['\u2019]s\b")
_ENDS, _BEGINS = re.compile(r"[.,;:!?)\]]['\"\u201d\u2019]*$"), re.compile(r"^['\"\u201c\u2018]*[(\[]")


def _singular(word: str) -> str:
    """As the service compares names (``normalize_name``)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("sses"):
        return word[:-2]
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word


def _tokens(text: str) -> List[str]:
    return [_singular(t) for t in _TOKEN.findall(_POSSESSIVE.sub("", unicodedata.normalize("NFKC", text)).lower())]


class Match(NamedTuple):
    term: dict
    first: int                                      # words of the text, both included
    last: int


class Terms:
    def __init__(self, terms: Iterable[dict]):
        self._by_words: Dict[Tuple[str, ...], dict] = {}
        self._exact: Dict[str, dict] = {}           # one or two letters: only when written exactly the same
        terms = list(terms)
        for names in ([(t["name"], t) for t in terms], [(a, t) for t in terms for a in t.get("aliases", ())]):      # a name wins over an alias
            for name, term in names:
                name = name.strip()
                if len(name) <= 2:
                    self._exact.setdefault(name, term)
                elif words := tuple(_tokens(_ARTICLE.sub("", _PAREN.sub("", name)))):
                    self._by_words.setdefault(words, term)
        self._longest = max((len(w) for w in self._by_words), default=0)

    def __bool__(self) -> bool:
        return bool(self._by_words or self._exact)

    def at(self, words: Sequence[str], index: int) -> Optional[Match]:
        """The longest term that contains the word at ``index``."""
        begin = max(0, index - AROUND)
        near = list(words[begin:index + AROUND + 1])
        found = [m for joined in (True, False) if (m := self._longest_at(near, index - begin, joined))]
        if found:
            term, first, last, _ = max(found, key=lambda m: m[3])
            return Match(term, first + begin, last + begin)
        exact = self._exact.get(words[index].strip(".,;:!?()[]'\"\u201c\u201d\u2018\u2019"))
        return Match(exact, index, index) if exact else None

    def _longest_at(self, words: List[str], index: int, joined: bool) -> Optional[tuple]:
        pieces = []                                 # (token, first word, last word, can a term go on from the token before)
        n, after_break = 0, True
        while n < len(words):
            word, last = words[n], n
            if joined and word.endswith(("-", "\u00ad")) and n + 1 < len(words) and words[n + 1][:1].islower():      # broken at the end of a line
                word, last = word[:-1] + words[n + 1], n + 1
            for i, token in enumerate(_tokens(word)):
                pieces.append((token, n, last, i > 0 or not (after_break or _BEGINS.match(word))))
            after_break = bool(_ENDS.search(word))
            n = last + 1
        here = [i for i, p in enumerate(pieces) if p[1] <= index <= p[2]]
        if not here:
            return None
        for size in range(min(self._longest, len(pieces)), 0, -1):
            for start in range(max(0, here[0] - size + 1), min(here[-1], len(pieces) - size) + 1):
                part = pieces[start:start + size]
                term = self._by_words.get(tuple(p[0] for p in part))
                if term and all(p[3] for p in part[1:]):
                    return term, part[0][1], part[-1][2], size
        return None

    def all_in(self, words: Sequence[str]) -> List[Match]:
        out, n = [], 0
        while n < len(words):
            match = self.at(words, n)
            if match and match.first >= n:
                out.append(match)
                n = match.last + 1
            else:
                n += 1
        return out

    def named(self, text: str) -> Optional[dict]:
        """For a selection: the term that it is."""
        text = text.strip()
        return self._exact.get(text) or self._by_words.get(tuple(_tokens(_ARTICLE.sub("", text))))


def words_around(before: str, word: str, after: str) -> Tuple[List[str], int]:
    """The words of a text that was cut around the word under the pointer, and which one that is."""
    first = before.split()
    index = len(first) if not before or before[-1:].isspace() else len(first) - 1
    return (before + word + after).split(), max(0, index)


def seen_to(sections: Sequence, viewer) -> float:
    """The last reading position (``ordinal``) of what the reader has in front of them; ``math.inf`` = the end of the document."""
    if viewer.page_count():
        after = [s.ordinal for s in sections if s.page_start > viewer.get_current_page()]
    else:
        here = viewer.last_section_in_sight([(s.ordinal, s.title) for s in sections])
        after = [s.ordinal for s in sections if s.ordinal > (here if here is not None else sections[0].ordinal)]
    return min(after) - 1 if after else math.inf
