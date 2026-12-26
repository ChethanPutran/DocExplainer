"""How long the reader really reads: only while the app is in front and something moved in the last two minutes."""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Tuple

IDLE_S = 120            # no scrolling, pointer movement or typing for so long: the reader has gone
SAVE_EVERY_S = 60       # at most this much is lost when the app is closed
LONGEST_STEP_S = 15     # a longer gap between two looks means that the computer slept


class ReadingClock:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._doc, self._seen = "", None
        self._looked = self._moved = clock()
        self._seconds = 0.0

    def look(self, doc_id: str, seen: Any) -> Optional[Tuple[str, float]]:
        """Called every few seconds with the document in front ("" = none, or the app is not in front) and whatever changes
        when the reader does something. Returns ``(doc_id, seconds)`` when there is time to save."""
        now, done = self._clock(), None
        step, self._looked = now - self._looked, now
        if doc_id != self._doc:
            if self._doc and self._seconds >= 1:
                done = (self._doc, self._seconds)
            self._doc, self._seen, self._moved, self._seconds = doc_id, seen, now, 0.0
            return done
        if seen != self._seen:
            self._seen, self._moved = seen, now
        if doc_id and step <= LONGEST_STEP_S and now - self._moved <= IDLE_S:
            self._seconds += step
        if self._seconds >= SAVE_EVERY_S:
            done, self._seconds = (doc_id, self._seconds), 0.0
        return done
