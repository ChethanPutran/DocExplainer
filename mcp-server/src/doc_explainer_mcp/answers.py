"""Slow answers. The work is a task of this process, not of a request: the client opens a new connection for every call, and
one that gave up must not stop the work, or start it again."""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, Generic, Hashable, Optional, Tuple, TypeVar

from mcp.server.mcpserver.exceptions import ToolError

from .problems import UNEXPECTED

logger = logging.getLogger(__name__)

T = TypeVar("T")
UNKNOWN = "This answer_id is unknown or has expired; call the tool that gave it again."
FULL = "Too many answers are being written right now; wait for one with get_answer and try again."


@dataclass
class Entry(Generic[T]):
    id: str
    tool: str
    key: Hashable
    task: "asyncio.Task[Tuple[Optional[T], str]]"
    finished_at: Optional[float] = None


class Answers(Generic[T]):
    def __init__(self, limit: int = 20, keep_seconds: float = 3600, clock: Callable[[], float] = time.monotonic):
        self._limit, self._keep, self._clock = limit, keep_seconds, clock
        self._entries: Dict[str, Entry[T]] = {}

    def start(self, tool: str, key: Hashable, work: Callable[[], Awaitable[T]]) -> Entry[T]:
        """Begin the work, or join the same request that is still running."""
        self._forget_old()
        for entry in self._entries.values():
            if entry.key == (tool, key) and not entry.task.done():
                return entry
        if len(self._entries) >= self._limit:
            oldest = min((e for e in self._entries.values() if e.task.done()), key=lambda e: e.finished_at or 0, default=None)
            if oldest is None:
                raise ToolError(FULL)
            del self._entries[oldest.id]
        entry = Entry(uuid.uuid4().hex, tool, (tool, key), asyncio.create_task(self._outcome(work)))
        entry.task.add_done_callback(lambda _: setattr(entry, "finished_at", self._clock()))
        self._entries[entry.id] = entry
        return entry

    def get(self, answer_id: str) -> Entry[T]:
        self._forget_old()
        if answer_id not in self._entries:
            raise ToolError(UNKNOWN)
        return self._entries[answer_id]

    def discard(self, entry: Entry[T]) -> None:
        self._entries.pop(entry.id, None)

    @staticmethod
    async def wait(entry: Entry[T], seconds: float) -> Optional[T]:
        """The result, or None if it is not there in time. Giving up does not touch the work."""
        await asyncio.wait({entry.task}, timeout=seconds)
        if not entry.task.done():
            return None
        if entry.task.cancelled():
            raise ToolError(UNKNOWN)
        result, problem = entry.task.result()
        if problem:
            raise ToolError(problem)
        return result

    async def close(self) -> None:
        tasks = [e.task for e in self._entries.values() if not e.task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._entries.clear()

    @staticmethod
    async def _outcome(work: Callable[[], Awaitable[T]]) -> Tuple[Optional[T], str]:
        """Never raises: nobody may be waiting, and asyncio would log the error with its text."""
        try:
            return await work(), ""
        except ToolError as e:
            return None, str(e)
        except Exception as e:  # noqa: BLE001 - only its type: the message can hold text of a document
            logger.error("An answer failed unexpectedly (%s)", type(e).__name__)
            return None, UNEXPECTED

    def _forget_old(self) -> None:
        limit = self._clock() - self._keep
        for entry in [e for e in self._entries.values() if e.finished_at is not None and e.finished_at < limit]:
            del self._entries[entry.id]
