"""Papers that a paper builds on, and papers that build on it, from two public citation indexes.

Asked only when the reader presses a button. What leaves the computer is the paper's arXiv id or DOI, or its title when it has neither or
the index does not know them; nothing about the reader or the other papers.

Semantic Scholar marks the references a paper really leans on, so it is asked first for prerequisites. OpenAlex can sort by how often a
paper is cited, so it is asked first for follow-ups (the other lists only the newest ones). Each stands in when the other is busy or
knows nothing.
"""
from __future__ import annotations

import html
import re
import time
from typing import Callable, Iterable, List, Optional, Tuple
from urllib.parse import quote

import httpx

from .paper_link import _details, doi_link, doi_of
from .url_download import DownloadError

PREREQUISITES, FOLLOW_UPS = "prerequisites", "follow_ups"
MOST = 30
_SCHOLAR, _ALEX = "https://api.semanticscholar.org/graph/v1/paper", "https://api.openalex.org/works"
_WAITS = (1.5, 3.0)                         # Semantic Scholar shares one small allowance among everybody without a key
_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})", re.I)


class _Unknown(Exception):
    """The index does not have this paper."""


def title_key(title: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", title.lower()).split())


def known_as(found: dict, papers: Iterable[dict]) -> Optional[dict]:
    """The paper of the reader's list that this is, by the rules of the service: arXiv id, then DOI, then title."""
    papers = list(papers)
    for name in ("arxiv_id", "doi"):
        same = next((p for p in papers if found[name] and p[name].lower() == found[name].lower()), None)
        if same:
            return same
    return next((p for p in papers if title_key(p["title"]) == title_key(found["title"])
                 and not (p["arxiv_id"] and found["arxiv_id"]) and not (p["doi"] and found["doi"])), None)


def _paper(title: str, people: List[str], year, arxiv: str, doi: str, citations, key: bool = False) -> dict:
    title = html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", title or ""))       # publishers put <i> and <sub> into titles
    doi = doi_of(doi or "")
    if doi.lower().startswith("10.48550/arxiv."):                               # arXiv's own DOI says no more than the id
        arxiv, doi = arxiv or doi[len("10.48550/arxiv."):], ""
    arxiv = arxiv if _ARXIV_ID.fullmatch(arxiv or "") else ""
    url = f"https://arxiv.org/abs/{arxiv}" if arxiv else doi_link(doi) if doi else ""
    return {**_details(url, title, people, str(year or ""), doi), "citations": int(citations or 0), "key": key}


class _Index:
    def __init__(self, client: httpx.Client, wait: Callable[[float], None]):
        self.client, self.wait = client, wait

    def get(self, url: str, **params) -> dict:
        for pause in (*_WAITS, None):
            response = self.client.get(url, params=params)
            if response.status_code != 429 or pause is None:
                break
            self.wait(pause)
        if response.status_code == 404:
            raise _Unknown()
        if response.status_code == 429:
            raise DownloadError("is busy, try again in a minute")
        if response.status_code >= 400:
            raise DownloadError(f"answered {response.status_code} {response.reason_phrase}")
        return response.json()


class _Scholar(_Index):
    name = "Semantic Scholar"
    fields = "title,authors,year,externalIds,citationCount"

    def _ids(self, paper: dict):
        if paper["arxiv_id"]:
            yield f"ARXIV:{paper['arxiv_id']}"
        if paper["doi"]:
            yield f"DOI:{quote(paper['doi'], safe='/')}"
        best = (self.get(f"{_SCHOLAR}/search/match", query=paper["title"], fields="title").get("data") or [{}])[0]
        if title_key(best.get("title") or "") == title_key(paper["title"]):
            yield best["paperId"]

    def ask(self, paper: dict, kind: str) -> List[dict]:
        what, inside = ("references", "citedPaper") if kind == PREREQUISITES else ("citations", "citingPaper")
        for paper_id in self._ids(paper):
            try:
                rows = self.get(f"{_SCHOLAR}/{paper_id}/{what}", fields=f"{self.fields},isInfluential", limit=1000).get("data") or []
            except _Unknown:
                continue
            found = []
            for row in rows:
                p = row.get(inside) or {}
                ids = p.get("externalIds") or {}
                found.append(_paper(p.get("title"), [a.get("name") or "" for a in p.get("authors") or []], p.get("year"), ids.get("ArXiv") or "",
                                    ids.get("DOI") or "", p.get("citationCount"), bool(row.get("isInfluential"))))
            return sorted(found, key=lambda f: (not f["key"], -f["citations"]))
        raise _Unknown()


class _Alex(_Index):
    name = "OpenAlex"

    def _work(self, paper: dict) -> str:
        for doi in (f"10.48550/arXiv.{paper['arxiv_id']}" if paper["arxiv_id"] else "", paper["doi"]):
            if doi:
                try:
                    return self.get(f"{_ALEX}/doi:{quote(doi, safe='/')}", select="id")["id"]
                except _Unknown:
                    pass
        # (commas and bars have a meaning in a filter)
        same = [w for w in self.get(_ALEX, filter=f"title.search:{title_key(paper['title'])}", select="id,title", **{"per-page": 10}).get("results") or []
                if title_key(w.get("title") or "") == title_key(paper["title"])]
        if not same:
            raise _Unknown()
        return same[0]["id"]

    def ask(self, paper: dict, kind: str) -> List[dict]:
        work = self._work(paper).rsplit("/", 1)[-1]
        rows = self.get(_ALEX, filter=f"{'cited_by' if kind == PREREQUISITES else 'cites'}:{work}", sort="cited_by_count:desc",
                        select="title,doi,ids,publication_year,cited_by_count,authorships", **{"per-page": MOST + 10}).get("results") or []
        return [_paper(w.get("title"), [(a.get("author") or {}).get("display_name") or "" for a in w.get("authorships") or []],
                       w.get("publication_year"), ((w.get("ids") or {}).get("arxiv") or "").rsplit("/abs/", 1)[-1], w.get("doi") or "",
                       w.get("cited_by_count")) for w in rows]


def _distinct(paper: dict, found: List[dict]) -> List[dict]:
    """Without papers that have no title, come twice, or are the paper itself."""
    seen, out = [paper], []
    for f in found:
        if f["title"] and known_as(f, seen) is None:
            seen.append(f)
            out.append(f)
    return out


def suggest(paper: dict, kind: str, transport: Optional[httpx.BaseTransport] = None, wait: Callable[[float], None] = time.sleep) -> Tuple[str, List[dict]]:
    """(which index answered, the papers, best first). Raises ``DownloadError``, ready to be shown."""
    problems = []
    with httpx.Client(follow_redirects=True, timeout=20, transport=transport, headers={"User-Agent": "doc-explainer"}) as client:
        for index in (_Scholar, _Alex) if kind == PREREQUISITES else (_Alex, _Scholar):
            try:
                found = _distinct(paper, index(client, wait).ask(paper, kind))
                if found:
                    return index.name, found[:MOST]
                problems.append(f"{index.name} lists {'no references of' if kind == PREREQUISITES else 'no papers that cite'} this paper")
            except _Unknown:
                problems.append(f"{index.name} does not know this paper")
            except DownloadError as e:
                problems.append(f"{index.name} {e}")
            except httpx.HTTPError:
                problems.append(f"{index.name} could not be reached")
            except (ValueError, KeyError, TypeError, AttributeError):
                problems.append(f"{index.name} gave an answer that could not be read")
    raise DownloadError("No suggestions: " + "; ".join(problems) + "." + (
        "" if paper["arxiv_id"] or paper["doi"] else " The paper has no arXiv id or DOI: adding its link with Edit helps to find it."))
