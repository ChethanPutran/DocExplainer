"""For whom and what the requests made right now are. Set where a call enters the service, read where the model is asked."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Iterator, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Charge:
    user_id: str = ""
    activity: str = "other"             # chat | library | summary | knowledge | quiz | synthesis | placement | news | speech | embeddings | ocr | settings | other
    doc_id: str = ""
    session_id: str = ""


_current: ContextVar[Charge] = ContextVar("charge", default=Charge())


def current_charge() -> Charge:
    return _current.get()


@contextmanager
def charged_to(user_id: str, activity: str, doc_id: str = "", session_id: str = "") -> Iterator[None]:
    token = _current.set(Charge(user_id, activity, doc_id, session_id))
    try:
        yield
    finally:
        _current.reset(token)


def within(charge: Charge, items: Iterator[T]) -> Iterator[T]:
    """``items`` with ``charge`` set while each is made. A server takes the pieces of a stream on different threads, and a setting made
    on one is not seen on the next."""
    context = copy_context()
    context.run(_current.set, charge)
    end = object()
    try:
        while (item := context.run(next, items, end)) is not end:
            yield item
    finally:
        close = getattr(items, "close", None)
        if close:
            context.run(close)
