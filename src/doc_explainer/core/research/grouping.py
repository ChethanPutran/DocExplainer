"""Which papers belong together, judged by how close their texts are in meaning. Pure functions: the vectors are given.

The results are suggestions. A title says little, and neighbouring topics are easily mixed.
"""
from __future__ import annotations

import re
from collections import Counter
from operator import mul
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CLOSE = 0.32            # measured with all-MiniLM-L6-v2 on titles of known topics (D03, section 4)
FEW = 0.12              # added to the limit for a group of one, half of it for two, and so on: one text says little about a topic
LINKED = 0.2            # how much closer two papers count when one builds on the other
_NAME_WORDS = 3
_WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_COMMON = frozenset("""a an all and approach approaches are as at based be better beyond by can comprehensive do does efficient efficiently for framework
from how improved improving in into introduction is it its large learning method methods model modeling modelling models need network networks
new novel of on or our over paper review scalable simple study survey system systems that the their theory through to toward towards training
under understanding unified using via we what when where which why with without you your""".split())
_WEAK = frozenset("learning model modeling modelling models network networks system systems theory training".split())    # fine inside a name, no name alone


class Closeness:
    """How close two items are, from -1 to 1. The vectors have length 1."""

    def __init__(self, vectors: Mapping[str, Sequence[float]], links: Iterable[Tuple[str, str]] = ()):
        self._vectors, self._links = vectors, {frozenset(pair) for pair in links}
        self._known: Dict[Tuple[str, str], float] = {}

    def __call__(self, a: str, b: str) -> float:
        key = (a, b) if a < b else (b, a)
        if key not in self._known:
            near = sum(map(mul, self._vectors[a], self._vectors[b]))
            self._known[key] = min(1.0, near + LINKED) if frozenset(key) in self._links else near
        return self._known[key]

    def to_group(self, item: str, group: Sequence[str]) -> float:
        return sum(self(item, other) for other in group) / len(group)


def best_group(item: str, members: Mapping[str, Sequence[str]], closeness: Closeness) -> Optional[str]:
    """The group that ``item`` is closest to, among those it is close enough to."""
    near = [(closeness.to_group(item, ids), key) for key, ids in members.items() if ids]
    return max(((n, key) for n, key in near if n >= CLOSE + FEW / len(members[key])), default=(0.0, None))[1]


def groups(ids: Sequence[str], closeness: Closeness) -> List[List[str]]:
    """Merge the two closest groups until none are close enough. Largest first; an item that fits nowhere stays alone."""
    found = {n: [i] for n, i in enumerate(ids)}
    total = {(a, b): closeness(ids[a], ids[b]) for a in found for b in found if a < b}       # sums over all pairs of two groups
    while total:
        (a, b), near = max(((pair, s / (len(found[pair[0]]) * len(found[pair[1]]))) for pair, s in total.items()), key=lambda x: x[1])
        if near < CLOSE:
            break
        del total[a, b]
        found[a] += found.pop(b)
        for other in found:
            if other != a:
                total[min(a, other), max(a, other)] += total.pop((min(b, other), max(b, other)))
    return sorted(found.values(), key=len, reverse=True)


def _phrases(title: str) -> Dict[str, str]:
    """Runs of up to three words that could be a name: {compared form: as written}."""
    words = _WORD.findall(title)
    out: Dict[str, str] = {}
    for size in range(1, _NAME_WORDS + 1):
        for n in range(len(words) - size + 1):
            part = words[n:n + size]
            low = [w.lower() for w in part]
            if any(w in _COMMON and w not in _WEAK for w in low) or low[0] in _WEAK or all(w in _WEAK for w in low) or (size == 1 and len(low[0]) < 3):
                continue
            out.setdefault(" ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w for w in low), " ".join(part))
    return out


def name_of(ids: Sequence[str], titles: Mapping[str, str], closeness: Closeness, taken: Iterable[str] = ()) -> str:
    """The words that the titles of a group share and other titles do not; else the title nearest the middle of the group."""
    inside = [_phrases(titles[i]) for i in ids]
    count = Counter(p for found in inside for p in found)
    chosen = set(ids)
    outside = Counter(p for i, t in titles.items() if i not in chosen for p in _phrases(t))
    used = {t.lower() for t in taken}

    def worth(phrase: str) -> Tuple[float, str]:
        own = count[phrase]
        return own * own / (own + outside[phrase]) * (1 + phrase.count(" ")), phrase

    for phrase in sorted((p for p, n in count.items() if n > 1), key=worth, reverse=True):
        written = next(found[phrase] for found in inside if phrase in found)
        name = written[:1].upper() + written[1:]
        if name.lower() not in used:
            return name
    middle = titles[max(ids, key=lambda i: closeness.to_group(i, ids))]
    short = re.split(r":\s", middle)[0]
    short = short if len(short) <= 60 else short[:57].rsplit(" ", 1)[0] + "..."
    name, n = short, 2
    while name.lower() in used:
        name, n = f"{short} ({n})", n + 1
    return name
