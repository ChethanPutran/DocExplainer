"""When a concept is due for review (docs/design/d13-daily-review.md, section 2). Pure: worked out from the answers each time it is read,
so nothing is stored and nothing can go stale."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from typing import Iterable, Optional, Tuple

INTERVALS = (1, 3, 7, 16, 35, 60)       # days until the next review after 0, 1, 2, ... right answers in a row
DUE_BELOW = 0.6                         # what is still remembered on the day a concept is due


@dataclass(frozen=True)
class Review:
    last_seen: float                    # unix time of the last graded answer, or of the first meeting if there is none
    interval: int                       # days
    days: int                           # since ``last_seen``: the day changes at midnight, where the reader is
    due_at: float                       # unix time: the midnight at which the due day begins
    graded: bool = True                 # there was an answer; False = only met so far

    @property
    def due(self) -> bool:
        return self.days >= self.interval

    @property
    def retention(self) -> float:
        """1 on the day of the answer, exactly ``DUE_BELOW`` on the day it is due."""
        return DUE_BELOW ** (self.days / self.interval)


def day_of(at: float, zone: Optional[tzinfo]) -> date:
    return datetime.fromtimestamp(at, zone).date()


def review(answers: Iterable[Tuple[float, bool]], first_met: float, now: float, zone: Optional[tzinfo] = None) -> Review:
    """``answers``: graded ones about this concept, oldest first. Without any, it is due the day after it was first met."""
    in_a_row, last, counted_on = 0, None, None
    for at, correct in answers:
        last, day = at, day_of(at, zone)
        if not correct:
            in_a_row, counted_on = 0, None
        elif day != counted_on:                         # repeating it at once says little about memory
            in_a_row, counted_on = in_a_row + 1, day
    graded, last = last is not None, first_met if last is None else last
    interval, seen_on = INTERVALS[min(in_a_row, len(INTERVALS) - 1)], day_of(last, zone)
    due_on = seen_on + timedelta(days=interval)
    return Review(last, interval, max(0, (day_of(now, zone) - seen_on).days), datetime(due_on.year, due_on.month, due_on.day, tzinfo=zone).timestamp(),
                  graded)
