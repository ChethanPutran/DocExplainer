"""The reader's time zone (Settings > General). Every time the app shows goes through here; what is stored stays UTC."""
from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import List, Optional, Union
from zoneinfo import ZoneInfo, available_timezones

from PySide6.QtCore import QTimeZone

logger = logging.getLogger(__name__)
AUTO = "auto"
_name = ""                                      # empty = the computer's


def computer_zone() -> str:
    return bytes(QTimeZone.systemTimeZoneId().data()).decode()


def zones() -> List[str]:
    """The zones to choose from: places, without the old names that are kept for old programs."""
    regions = ("Africa/", "America/", "Antarctica/", "Arctic/", "Asia/", "Atlantic/", "Australia/", "Europe/", "Indian/", "Pacific/")
    return ["UTC", *sorted(z for z in available_timezones() if z.startswith(regions))]


def is_zone(name: str) -> bool:
    try:
        ZoneInfo(name)
        return True
    except (KeyError, ValueError, OSError):     # (OSError: a folder such as "Asia")
        return False


def set_zone(name: str) -> None:
    global _name
    if name != AUTO and not is_zone(name):
        logger.warning("There is no time zone %r: the computer's is used. Choose one in Settings > General.", name)
        name = AUTO
    _name = "" if name == AUTO else name


def zone_name() -> str:
    """For the service, which writes some times itself. Empty (the service then uses its own) when the computer's zone has no name."""
    if _name:
        return _name
    name = computer_zone()
    return name if is_zone(name) else ""


def offset(name: str) -> str:
    """"UTC+05:30", as it is today."""
    text = datetime.now(ZoneInfo(name)).strftime("%z")
    return f"UTC{text[:3]}:{text[3:5]}"


def _zone() -> Optional[ZoneInfo]:
    return ZoneInfo(_name) if _name else None   # None = the computer's, also where its zone has no name


def now() -> datetime:
    return datetime.now(timezone.utc).astimezone(_zone())


def today() -> date:
    return now().date()


def at(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, timezone.utc).astimezone(_zone())


def stamp(moment: Union[str, None], seconds: bool = False) -> str:
    """A time as the service writes it (ISO, UTC) -> "26 Dec 2026, 14:05"."""
    if not moment:
        return ""
    try:
        when = datetime.fromisoformat(moment.replace("Z", "+00:00"))
    except ValueError:
        return moment
    when = (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).astimezone(_zone())
    return f"{when.day} {when:%b %Y, %H:%M:%S}" if seconds else f"{when.day} {when:%b %Y, %H:%M}"


def short_day(day: Optional[date]) -> str:
    """"26 Dec", with the year if it is not this one."""
    return "" if day is None else f"{day.day} {day:%b}" + (f" {day.year}" if day.year != today().year else "")


def day_of(moment: Union[str, None]) -> str:
    """The day of ``stamp`` alone, for a list."""
    try:
        when = datetime.fromisoformat((moment or "").replace("Z", "+00:00"))
    except ValueError:
        return moment or ""
    return short_day((when if when.tzinfo else when.replace(tzinfo=timezone.utc)).astimezone(_zone()).date())
