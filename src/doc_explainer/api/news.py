"""The issues of the bell (docs/design/d22-news.md). The app asks the public services; this only chooses, writes and keeps."""
from __future__ import annotations

from typing import Any, Callable, Optional

from doc_explainer.core.usage import charged_to

from .schemas import NewsBody, NewsChanges, NewsIssueOut, NewsOut, NewsSummaryBody
from .time_zone import zone_of


class NewsApi:
    def __init__(self, system: Any, guard: Callable):
        self._sys, self._guard = system, guard

    def _issue(self, user_id: str, issue_id: str, time_zone: Optional[str]) -> NewsIssueOut:
        return NewsIssueOut.model_validate(self._guard(lambda: self._sys.news.issue(user_id, issue_id, zone_of(time_zone))))

    def news(self, user_id: str, every: str = "week", time_zone: Optional[str] = None) -> NewsOut:
        news, zone = self._sys.news, zone_of(time_zone)
        issues = self._guard(lambda: news.issues(user_id, zone))
        return NewsOut.model_validate({"issues": issues, "unread": sum(not i["read"] for i in issues), "due": self._guard(lambda: news.due(user_id, every, zone)),
                                       "next_paper": self._guard(lambda: news.next_paper(user_id))})

    def make(self, user_id: str, body: NewsBody) -> NewsIssueOut:
        papers = None if body.papers is None else [p.model_dump() for p in body.papers]
        with charged_to(user_id, "news"):
            made = self._guard(lambda: self._sys.news.make(user_id, body.start, body.end, body.every, zone_of(body.time_zone), papers,
                                                           [c.model_dump() for c in body.counts], body.language))
        return self._issue(user_id, made, body.time_zone)

    def write(self, user_id: str, issue_id: str, body: NewsSummaryBody) -> NewsIssueOut:
        with charged_to(user_id, "news"):
            self._guard(lambda: self._sys.news.write(user_id, issue_id, body.language))
        return self._issue(user_id, issue_id, body.time_zone)

    def change(self, user_id: str, issue_id: str, body: NewsChanges) -> NewsIssueOut:
        self._guard(lambda: self._sys.news.mark(user_id, issue_id, body.read))
        return self._issue(user_id, issue_id, None)

    def delete(self, user_id: str, issue_id: str) -> None:
        self._guard(lambda: self._sys.news.delete(user_id, issue_id))
