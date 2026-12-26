"""What was spent, with the names of the reader's documents and conversations. The ledger itself knows only ids."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from doc_explainer.core.usage import UsageLedger

from .llm_settings import LlmSettings
from .schemas import UsageReport
from .time_zone import zone_of


class UsageApi:
    def __init__(self, system: Any, documents: Callable[[str], List[dict]], llm: LlmSettings):
        self._sys, self._documents, self._llm = system, documents, llm

    def report(self, user_id: str, days: int = 0, time_zone: Optional[str] = None) -> UsageReport:
        found = self._sys.usage.report(user_id, self._llm.price_of, days, zone_of(time_zone))
        titles = {d["doc_id"]: d["title"] for d in self._documents(user_id)}
        documents: Dict[str, dict] = {}
        for (doc_id, session_id, activity), amount in found.pop("by_place").items():
            known = doc_id if doc_id in titles else ""                      # deleted ones are added up without a name
            kind = "document" if known else "deleted" if doc_id else "none"
            doc = documents.setdefault(known or kind, {"doc_id": known, "title": titles.get(known, ""), "kind": kind, "parts": {}, "names": None})
            UsageLedger.add(doc, amount)
            if known:
                if session_id and doc["names"] is None:
                    doc["names"] = {s.id: s.title for s in self._sys.chat.list_sessions(user_id, doc_id)}
                session = session_id if session_id in (doc["names"] or {}) else ""
                key = ("session", session) if session else ("deleted_session", "") if session_id else ("activity", activity)
                part = doc["parts"].setdefault(key, {"kind": key[0], "session_id": session, "activity": "" if session_id else activity,
                                                     "title": (doc["names"] or {}).get(session, "")})
                UsageLedger.add(part, amount)
        entries = [{**d, "parts": sorted(d["parts"].values(), key=lambda p: -p["cost"])} for d in documents.values()]
        account = self._llm.account_pages()
        return UsageReport.model_validate({**found, "documents": sorted(entries, key=lambda d: -d["cost"]), **account,
                                           "balance": self._sys.usage.balance(user_id, account["provider"], self._llm.price_of)})

    def set_balance(self, amount: Optional[float]) -> None:
        self._sys.usage.set_balance(self._llm.account_pages()["provider"], amount)
