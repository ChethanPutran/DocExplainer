"""The reader's time zone, for the few times the service writes itself. Without one, this computer's."""
from __future__ import annotations

from typing import Optional
from zoneinfo import ZoneInfo

from .errors import ServiceError


def zone_of(name: Optional[str]) -> Optional[ZoneInfo]:
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        raise ServiceError("invalid_params", f"There is no time zone {name!r}. An example is Asia/Kolkata.") from None
