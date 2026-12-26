"""The notes and highlights of a document as Markdown, and as words for the question box."""
from __future__ import annotations

from typing import List

from ...utils import clock

QUESTION_CHARS = 4000                       # of the marked text


def when(item: dict) -> str:
    seconds = item.get("changed_at") or item.get("created_at")
    if not seconds:                         # from before times were kept
        return ""
    moment = clock.at(seconds)
    return f"{moment.day} {moment:%b %Y, %H:%M}"


def marked(item: dict) -> str:
    """The marked words in one line. (Qt writes paragraph ends as U+2029.)"""
    return " ".join(item.get("text", "").split())


def markdown(title: str, items: List[dict]) -> str:
    """The marked words as a quote, the note below, and where and when."""
    parts = [f"# Notes: {title}"]
    for item in items:
        about = ", ".join(x for x in (f"page {item['page'] + 1}" if "page" in item else "", when(item)) if x)
        parts += [x for x in (f"> {marked(item)}" if marked(item) else "", item.get("note", "").strip(), f"*{about}*" if about else "") if x]
        parts.append("---")
    return "\n\n".join(parts[:-1] if len(parts) > 1 else parts) + "\n"


def question(item: dict) -> str:
    """For the question box: the reader completes it, and can change it, before anything is sent."""
    page = f" (page {item['page'] + 1})" if "page" in item else ""
    text, note = marked(item)[:QUESTION_CHARS], item.get("note", "").strip()
    return "\n".join(x for x in (f"About this passage{page}: \u201c{text}\u201d" if text else f"About a place on page {item.get('page', 0) + 1}",
                                 f"My note: {note}" if note else "") if x) + "\n"
