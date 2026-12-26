"""Which paragraphs of a long document go into a prompt."""
from __future__ import annotations

from typing import List, Pattern, Protocol, Sequence, TypeVar


class HasHeadingAndText(Protocol):
    heading: str
    text: str


P = TypeVar("P", bound=HasHeadingAndText)


def select(passages: Sequence[P], limit: int, first: Pattern) -> List[P]:
    """In reading order: all of them when they fit, else those under a heading that ``first`` finds, then the rest, until ``limit`` characters."""
    if sum(len(p.text) for p in passages) <= limit:
        return list(passages)
    wanted = [i for i, p in enumerate(passages) if first.search(p.heading)]
    order = wanted + [i for i in range(len(passages)) if i not in set(wanted)]
    chosen, used = set(), 0
    for i in order:
        size = len(passages[i].text)
        if used + size > limit:
            continue
        chosen.add(i)
        used += size
    return [passages[i] for i in sorted(chosen)]
