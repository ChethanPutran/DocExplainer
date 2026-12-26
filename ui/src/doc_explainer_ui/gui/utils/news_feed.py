"""What was written and discussed in some days, from two public services (docs/design/d22-news.md, section 3).

What leaves the computer: the days, to Hugging Face; the days and the search words of the reader's areas, to arXiv. Nothing about the reader's papers."""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

import httpx

_PAPERS, _ARXIV = "https://huggingface.co/api/daily_papers", "https://export.arxiv.org/api/query"
_FIELDS = "(cat:cs.* OR cat:stat.ML OR cat:eess.*)"         # "diffusion model" is also a word of physics
_BETWEEN = 3.0                                              # seconds: arXiv asks for this
_AGAIN = (10.0, 30.0)
_MOST = 100                                                 # of a day, which has about 50
_TOTAL = re.compile(r"<opensearch:totalResults[^>]*>(\d+)<")


class NothingFound(Exception):
    """Neither service answered."""


def _get(client: httpx.Client, wait: Callable[[float], None], url: str, **params) -> Optional[httpx.Response]:
    for pause in (*_AGAIN, None):
        try:
            answer = client.get(url, params=params)
            if answer.status_code == 200:
                return answer
        except httpx.HTTPError:
            pass
        if pause is not None:
            wait(pause)
    return None


def _papers(client: httpx.Client, wait: Callable[[float], None], days: List[str]) -> Optional[List[dict]]:
    found = []
    for day in days:
        answer = _get(client, wait, _PAPERS, date=day, limit=_MOST)
        if answer is None:
            return None
        try:
            for item in answer.json():
                p = item["paper"]
                title = " ".join(str(p["title"]).split())[:500]
                if title:
                    found.append({"arxiv_id": str(p["id"])[:40], "title": title, "abstract": " ".join(str(p.get("summary") or "").split())[:10_000],
                                  "votes": max(0, int(p.get("upvotes") or 0)), "comments": max(0, int(item.get("numComments") or 0))})
        except (ValueError, KeyError, TypeError):           # the service changed its answers
            return None
    return found


def _days(period: dict) -> str:
    return f"submittedDate:[{period['start'].replace('-', '')}0000 TO {period['end'].replace('-', '')}2359]"


def _count(client: httpx.Client, wait: Callable[[float], None], search: str, periods: List[dict]) -> Optional[int]:
    wait(_BETWEEN)
    answer = _get(client, wait, _ARXIV, search_query=f"({search}) AND {_FIELDS} AND ({' OR '.join(map(_days, periods))})", max_results=1)
    found = _TOTAL.search(answer.text) if answer is not None else None
    return int(found.group(1)) if found else None


def fetch(due: dict, wait: Callable[[float], None], transport: Optional[httpx.BaseTransport] = None) -> Tuple[Optional[List[dict]], List[dict]]:
    """(papers of these days or None, new papers of each area). ``wait`` sleeps, and raises when the app is closing."""
    with httpx.Client(follow_redirects=True, timeout=30, transport=transport, headers={"User-Agent": "doc-explainer"}) as client:
        papers, counts = _papers(client, wait, due["days"]), []
        for area in due["areas"]:
            new = _count(client, wait, area["search"], [due])
            if new is None and not any(c["new"] is not None for c in counts):
                break                                       # it does not answer today: do not go on asking
            before = _count(client, wait, area["search"], due["before"]) if new is not None else None
            counts.append({"area_id": area["id"], "new": new, "before": before})
    if papers is None and not counts:
        raise NothingFound("Neither Hugging Face nor arXiv answered. The app tries again later.")
    return papers, counts
