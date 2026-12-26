"""Progress over a set of papers: counts, time, activity by week and a projected finish. Pure functions."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

from .models import ACTIVE, COMPLETED, Paper, Readiness, ReadingSession, Status

DAY = 86400
WINDOW_DAYS = 28            # the pace is measured over the last four weeks
MIN_PACE_DAYS = 7           # one long first evening is not a daily habit
WEEKS_SHOWN = 8


@dataclass
class Progress:
    total: int = 0                          # without the skipped ones
    completed: int = 0
    in_progress: int = 0
    remaining: int = 0                      # everything not completed, papers in progress included
    blocked: int = 0
    skipped: int = 0
    percent: float = 0.0
    spent_minutes: float = 0.0
    remaining_minutes: float = 0.0
    weekly_minutes: List[float] = field(default_factory=list)     # oldest first; the last one is the current week
    projected_date: str = ""                # empty: nothing left, or no recent reading to judge by


def _monday(at: float, zone: Optional[dt.tzinfo]) -> dt.date:
    day = dt.datetime.fromtimestamp(at, zone).date()
    return day - dt.timedelta(days=day.weekday())


def summarize(papers: Sequence[Paper], readiness: Mapping[str, Readiness], minutes: Mapping[str, float],
              sessions: Sequence[ReadingSession], pace_sessions: Sequence[ReadingSession], now: float,
              zone: Optional[dt.tzinfo] = None) -> Progress:
    """``papers`` may repeat (a paper can be in several collections); each counts once.

    ``pace_sessions`` is all the reader's reading: how much they read a day does not depend on the topic.
    ``zone`` is where the reader's days begin; None = this computer's."""
    distinct = {p.id: p for p in papers}
    counted = [p for p in distinct.values() if p.status is not Status.SKIPPED]
    spent: Dict[str, float] = {}
    weekly = [0.0] * WEEKS_SHOWN
    this_week = _monday(now, zone)
    for s in sessions:
        if s.paper_id not in distinct:
            continue
        spent[s.paper_id] = spent.get(s.paper_id, 0.0) + s.seconds / 60
        ago = (this_week - _monday(s.started_at, zone)).days // 7
        if 0 <= ago < WEEKS_SHOWN:
            weekly[WEEKS_SHOWN - 1 - ago] += s.seconds / 60
    todo = [p for p in counted if p.status not in COMPLETED]
    left = sum(max(0.0, minutes.get(p.id, 0.0) - spent.get(p.id, 0.0)) for p in todo)
    done = len(counted) - len(todo)
    return Progress(
        total=len(counted), completed=done, in_progress=sum(p.status in ACTIVE for p in counted), remaining=len(todo),
        blocked=sum(readiness.get(p.id) is Readiness.BLOCKED for p in counted), skipped=len(distinct) - len(counted),
        percent=round(100 * done / len(counted), 1) if counted else 0.0, spent_minutes=round(sum(spent.values()), 1),
        remaining_minutes=round(left, 1), weekly_minutes=[round(w, 1) for w in weekly],
        projected_date=_projection(left, pace_sessions, now, zone))


def _projection(minutes_left: float, sessions: Sequence[ReadingSession], now: float, zone: Optional[dt.tzinfo]) -> str:
    recent = [s for s in sessions if now - WINDOW_DAYS * DAY <= s.started_at <= now]
    read = sum(s.seconds for s in recent) / 60
    if minutes_left <= 0 or read < 1:
        return ""
    days = max(MIN_PACE_DAYS, min(WINDOW_DAYS, (now - min(s.started_at for s in recent)) / DAY))
    needed = math.ceil(minutes_left / (read / days))
    return "" if needed > 3650 else (dt.datetime.fromtimestamp(now, zone).date() + dt.timedelta(days=needed)).isoformat()
