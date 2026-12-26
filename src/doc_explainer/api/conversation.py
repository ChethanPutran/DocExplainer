"""How a conversation is sent, whether it is about one document or about several."""
from __future__ import annotations

import datetime as dt
from typing import Dict, Iterable, List, Optional

from doc_explainer.core.chat import Message, Note, Session

from .errors import ServiceError
from .schemas import ChatResult, ExportOut, MessageOut, NoteOut, SessionDetail, SessionOut
from .time_zone import zone_of

STAGE_TEXT = {"understanding": "Understanding your request", "searching": "Looking through the document",
              "thinking": "Thinking it through", "writing": "Writing the reply", "finishing": "Finishing up"}


def session_out(s: Session) -> SessionOut:
    return SessionOut(id=s.id, doc_id=s.doc_id, title=s.title, created_at=s.created_at, updated_at=s.updated_at, messages=s.messages, notes=s.notes)


def note_out(n: Note) -> NoteOut:
    return NoteOut(id=n.id, kind=n.kind, text=n.text, created_at=n.created_at)


def detail_out(session: Session, messages: List[Message], notes: List[Note]) -> SessionDetail:
    return SessionDetail(
        session=session_out(session),
        messages=[MessageOut(id=m.id, role=m.role, text=m.text, kind=m.kind, created_at=m.created_at, meta=m.meta) for m in messages],
        notes=[note_out(n) for n in notes])


def in_one_piece(events: Iterable[Dict]) -> ChatResult:
    """The same turn without streaming (JSON-RPC and plain clients)."""
    for ev in events:
        if ev["event"] == "done":
            return ChatResult.model_validate(ev["data"])
        if ev["event"] == "error":
            raise ServiceError(ev["data"]["code"], ev["data"]["message"])
    raise ServiceError("internal_error", "The reply ended without an answer.")


def export(detail: SessionDetail, about: str, time_zone: Optional[str]) -> ExportOut:
    """The conversation and its notes as one Markdown document. ``about``: "Document: ..." or "Collection: ..."."""
    zone = zone_of(time_zone)

    def when(ts: float) -> str:
        return dt.datetime.fromtimestamp(ts, zone).strftime("%Y-%m-%d %H:%M")
    title = detail.session.title or "Conversation"
    lines = [f"# {title}", "", f"*{about}*", ""]
    for m in detail.messages:
        lines += [f"**{'You' if m.role == 'user' else 'Tutor'}** ({when(m.created_at)})", "", m.text.strip(), ""]
        lines += _sources(m.meta.get("citations") or [])
    if detail.notes:
        lines += ["---", "", "## Notes", ""]
        for n in detail.notes:
            lines += [f"### {'Summary' if n.kind == 'summary' else 'Note'} ({when(n.created_at)})", "", n.text.strip(), ""]
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in title).strip() or "conversation"
    return ExportOut(filename=f"{safe}.md", markdown="\n".join(lines))


def _sources(citations: List[dict]) -> List[str]:
    """Of an answer from several documents: without them nobody can tell later which document says what."""
    names = dict.fromkeys(f"{c['title']}{', page ' + str(c['page']) if c.get('page') else ''}" for c in citations if c.get("title"))
    return [f"*Sources: {'; '.join(names)}*", ""] if names else []
