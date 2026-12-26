"""Which papers an issue shows, and how an area grew. No model: this can be worked out again and checked."""
from __future__ import annotations

import math
from operator import mul
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .periods import WEEKS_BEFORE

MOST_CLOSE = 4
CLOSE = 0.45                # of two texts with title and abstract, for all-MiniLM-L6-v2 (D22, section 2)


def discussed(papers: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The one with the most votes and comments first, each paper once."""
    best: Dict[str, Dict[str, Any]] = {}
    for p in papers:
        if p["arxiv_id"] not in best or p["votes"] + p["comments"] > best[p["arxiv_id"]]["votes"] + best[p["arxiv_id"]]["comments"]:
            best[p["arxiv_id"]] = dict(p)
    return sorted(best.values(), key=lambda p: (-(p["votes"] + p["comments"]), p["arxiv_id"]))


def close(papers: Sequence[Mapping[str, Any]], mine: Sequence[Mapping[str, Any]],
          embed: Callable[[Sequence[str]], Sequence[Sequence[float]]]) -> List[Tuple[Mapping[str, Any], str]]:
    """The papers closest to one of the reader's, with the id of that one. Compared on this computer."""
    if not papers or not mine:
        return []
    vectors = embed([f"{p['title']}. {p['abstract']}".strip() for p in (*papers, *mine)])
    new, old = vectors[:len(papers)], vectors[len(papers):]
    found = []
    for paper, v in zip(papers, new):
        near, i = max((sum(map(mul, v, o)), -n) for n, o in enumerate(old))
        if near >= CLOSE:
            found.append((near, paper, mine[-i]["id"]))
    return [(paper, i) for _, paper, i in sorted(found, key=lambda f: -f[0])[:MOST_CLOSE]]


def growth(new: Optional[int], before: Optional[int]) -> Dict[str, Any]:
    """``usual``: on the same days of an average week of the four before. ``trend`` says ``same`` unless the difference is more than chance would make."""
    if new is None:
        return {"new": None, "usual": None, "trend": ""}
    if before is None:
        return {"new": new, "usual": None, "trend": ""}
    usual = before / WEEKS_BEFORE
    trend = "same" if abs(new - usual) <= 2 * math.sqrt(max(1.0, usual + usual / WEEKS_BEFORE)) else "more" if new > usual else "fewer"
    return {"new": new, "usual": round(usual), "trend": trend}
