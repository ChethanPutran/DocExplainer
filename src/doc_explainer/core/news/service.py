from __future__ import annotations

import datetime as dt
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence

from ..common.ports import Embedder, JsonLLM, LLMError
from . import summary
from .choice import close, discussed, growth
from .models import Issue, NewsError
from .periods import EVERY, Period, before, days, latest
from .store import SqliteNewsStore


class Reader(Protocol):
    """What an issue needs to know of the reader."""

    def papers(self, user_id: str) -> List[Dict[str, Any]]:
        """{id, title, abstract, arxiv_id, doc_id, dropped} of each paper."""
        ...

    def areas(self, user_id: str) -> List[Dict[str, str]]:
        """{id, name, search}, in the reader's order."""
        ...

    def next_paper(self, user_id: str) -> Optional[Dict[str, str]]:
        """{id, title} of the first in the queue that can be read now."""
        ...

    def week(self, user_id: str, start: float, end: float) -> Dict[str, Any]:
        """{minutes, finished: [titles], placed: how many}."""
        ...


class NewsService:
    def __init__(self, store: SqliteNewsStore, llm: JsonLLM, embedder: Embedder, reader: Reader, *, clock: Callable[[], float] = time.time):
        self.store, self._llm, self._embedder, self._reader, self._clock = store, llm, embedder, reader, clock
        self._making = threading.Lock()                 # one issue at a time: the same period asked for twice is one request

    # ------------------------------------------------------------------ what there is
    def _due(self, user_id: str, every: str, zone: Optional[dt.tzinfo]) -> Optional[Period]:
        if every not in EVERY:
            raise NewsError("invalid_params", f"An issue is made every {' or '.join(EVERY)}.")
        period = latest(every, dt.datetime.fromtimestamp(self._clock(), zone).date())
        done = max((i.end for i in self.store.issues(user_id)), default="")
        return None if done >= period[0].isoformat() else period        # days that were in an issue do not come again, also after changing ``every``

    def due(self, user_id: str, every: str, zone: Optional[dt.tzinfo] = None) -> Optional[Dict[str, Any]]:
        """What to ask the public services for, or nothing."""
        period = self._due(user_id, every, zone)
        if period is None:
            return None
        return {"start": period[0].isoformat(), "end": period[1].isoformat(), "days": [d.isoformat() for d in days(period)],
                "before": [{"start": a.isoformat(), "end": b.isoformat()} for a, b in before(period)],
                "areas": [a for a in self._reader.areas(user_id) if a["search"]]}

    def issues(self, user_id: str, zone: Optional[dt.tzinfo] = None) -> List[Dict[str, Any]]:
        mine = {p["id"]: p for p in self._reader.papers(user_id)}
        return [self._view(user_id, i, mine, zone) for i in self.store.issues(user_id) if i.content]

    def next_paper(self, user_id: str) -> Optional[Dict[str, str]]:
        return self._reader.next_paper(user_id)

    def issue(self, user_id: str, issue_id: str, zone: Optional[dt.tzinfo] = None) -> Dict[str, Any]:
        return self._view(user_id, self._get(user_id, issue_id), {p["id"]: p for p in self._reader.papers(user_id)}, zone)

    def _get(self, user_id: str, issue_id: str) -> Issue:
        found = next((i for i in self.store.issues(user_id) if i.id == issue_id and i.content), None)
        if found is None:
            raise NewsError("news_not_found", "This issue does not exist (any more).")
        return found

    def _view(self, user_id: str, issue: Issue, mine: Mapping[str, Dict[str, Any]], zone: Optional[dt.tzinfo]) -> Dict[str, Any]:
        """The papers as they stand in the reader's list now, and the reader's own week."""
        c = issue.content
        ids = {p["arxiv_id"]: p for p in mine.values() if p["arxiv_id"]}

        def shown(p: Mapping[str, Any]) -> Dict[str, Any]:
            own, near = ids.get(p["arxiv_id"]), mine.get(p.get("near", ""))
            return {**{k: p[k] for k in ("arxiv_id", "title", "votes", "comments", "why")}, "abstract": p["abstract"], "paper_id": own["id"] if own else "",
                    "near_title": near["title"] if near else ""}
        first, last = dt.date.fromisoformat(issue.start), dt.date.fromisoformat(issue.end) + dt.timedelta(days=1)
        moment = lambda d: dt.datetime(d.year, d.month, d.day, tzinfo=zone).timestamp()  # noqa: E731
        return {"id": issue.id, "start": issue.start, "end": issue.end, "read": issue.read, "created_at": issue.created_at, "missing": c["missing"], "growth": c["growth"],
                "discussed": shown(c["discussed"]) if c["discussed"] else None, "close": [shown(p) for p in c["close"]], "summary": c["summary"],
                "summary_state": c["summary_state"], "titles": c["titles"], "week": self._reader.week(user_id, moment(first), moment(last))}

    # ------------------------------------------------------------------ a new one
    def make(self, user_id: str, start: str, end: str, every: str, zone: Optional[dt.tzinfo], papers: Optional[Sequence[Mapping[str, Any]]],
             counts: Sequence[Mapping[str, Any]], language: str = "") -> str:
        """The id of the issue. ``papers``: what was discussed, None = that service did not answer. ``counts``: {area_id, new, before}, None = the same."""
        with self._making:
            there = next((i for i in self.store.issues(user_id) if (i.start, i.end) == (start, end) and i.content), None)
            if there is not None:
                return there.id
            period = self._due(user_id, every, zone)
            if period is None or (period[0].isoformat(), period[1].isoformat()) != (start, end):
                raise NewsError("news_not_due", "No issue is due for these days.")
            counted = {c["area_id"]: c for c in counts}
            grown = [{"area_id": a["id"], "name": a["name"], **growth(counted.get(a["id"], {}).get("new"), counted.get(a["id"], {}).get("before"))}
                     for a in self._reader.areas(user_id) if a["search"]]
            missing = [name for name, gone in (("papers", papers is None), ("growth", any(g["new"] is None or g["usual"] is None for g in grown))) if gone]
            if papers is None and all(g["new"] is None for g in grown):
                raise NewsError("invalid_params", "Nothing was found out about these days.")
            ranked = discussed(papers or ())
            mine = [p for p in self._reader.papers(user_id) if not p["dropped"]]
            known = {p["arxiv_id"] for p in self._reader.papers(user_id)}
            top = {**ranked[0], "why": ""} if ranked else None
            near = [{**p, "why": "", "near": i} for p, i in close([p for p in ranked[1:] if p["arxiv_id"] not in known], mine, self._embedder.embed)]
            issue = Issue(uuid.uuid4().hex, start, end, {
                "missing": missing, "growth": grown, "discussed": top, "close": near, "summary": [], "titles": {}, "summary_state": "missing" if ranked else "none",
                "given": [{k: p[k] for k in ("arxiv_id", "title", "abstract")} for p in self._given(ranked, near)]}, False, self._clock())
            self.store.put(user_id, issue)
            if ranked:
                try:
                    self._write(user_id, issue, language)
                except LLMError:                        # the rest is worth showing; the reader can ask for the summary again
                    pass
            return issue.id

    @staticmethod
    def _given(ranked: Sequence[Mapping[str, Any]], near: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        first, chosen = ranked[:summary.PAPERS], {p["arxiv_id"] for p in near}
        return [*first, *(p for p in ranked[summary.PAPERS:] if p["arxiv_id"] in chosen)]

    def write(self, user_id: str, issue_id: str, language: str = "") -> None:
        """The summary, when it is missing."""
        with self._making:
            issue = self._get(user_id, issue_id)
            if issue.content["summary_state"] == "missing":
                self._write(user_id, issue, language)

    def _write(self, user_id: str, issue: Issue, language: str) -> None:
        c = issue.content
        shown = [p for p in (c["discussed"], *c["close"]) if p]
        sentences, whys = summary.read(self._llm.ask_json(summary.SYSTEM, summary.prompt(c["given"], [p["arxiv_id"] for p in shown], language)), c["given"])
        if not sentences and not whys:
            raise LLMError("The model's answer could not be used.")
        titles, about = {p["arxiv_id"]: p["title"] for p in c["given"]}, {i for s in sentences for i in s["papers"]}
        for p in shown:
            p["why"] = whys.get(p["arxiv_id"], "")
        now = next((i for i in self.store.issues(user_id) if i.id == issue.id), issue)          # read, or deleted, while the model was writing
        if now.content:
            now.content = {**c, "summary": sentences, "titles": {i: t for i, t in titles.items() if i in about}, "summary_state": "written", "given": []}
            self.store.put(user_id, now)

    # ------------------------------------------------------------------ the reader
    def mark(self, user_id: str, issue_id: str, read: bool) -> None:
        issue = self._get(user_id, issue_id)
        issue.read = read
        self.store.put(user_id, issue)

    def delete(self, user_id: str, issue_id: str) -> None:
        issue = self._get(user_id, issue_id)
        issue.content = {}
        self.store.put(user_id, issue)
