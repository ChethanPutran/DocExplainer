"""Which days an issue is about."""
from __future__ import annotations

import datetime as dt
from typing import List, Tuple

EVERY = ("week", "half")
WAIT = dt.timedelta(days=2)                 # what comes in on a weekend is listed by arXiv in the night to Tuesday
WEEKS_BEFORE = 4
Period = Tuple[dt.date, dt.date]


def latest(every: str, today: dt.date) -> Period:
    """The last period that is over and listed. A week goes from Monday to Sunday; its halves are Monday to Wednesday and Thursday to Sunday."""
    day = today - WAIT                      # the last day that counts as listed
    monday = day - dt.timedelta(days=day.weekday())
    at = lambda n: monday + dt.timedelta(days=n)  # noqa: E731
    if day.weekday() == 6:
        return (at(3) if every == "half" else monday), day
    if every == "half" and day.weekday() >= 2:
        return monday, at(2)
    return at(-4 if every == "half" else -7), at(-1)


def before(period: Period) -> List[Period]:
    """The same days of the four weeks before. Other days would not do: few papers come in on a weekend."""
    return [tuple(d - dt.timedelta(weeks=n) for d in period) for n in range(1, WEEKS_BEFORE + 1)]


def days(period: Period) -> List[dt.date]:
    return [period[0] + dt.timedelta(days=n) for n in range((period[1] - period[0]).days + 1)]
