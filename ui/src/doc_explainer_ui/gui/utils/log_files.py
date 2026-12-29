"""Log files that do not grow without end: rotated by size, or one file a day (``logging.rotate``).

The service and the app each have this module, word for word (the app cannot import the service's package):
``src/doc_explainer/config/log_files.py`` and ``ui/src/doc_explainer_ui/gui/utils/log_files.py``. Change both; a test compares them.
"""
from __future__ import annotations

import datetime as _dt
import logging
import os
import re
from logging.handlers import BaseRotatingHandler, RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional

ROTATIONS = ("size", "daily")


def file_handler(path: Path, rotate: str, max_file_size_mb: float, backup_count: int, keep_days: int,
                 today: Optional[Callable[[], _dt.date]] = None) -> logging.Handler:
    """``size``: ``path``, ``path.1`` ... ``path.<backup_count>``, each at most ``max_file_size_mb``.
    ``daily``: ``path`` holds today; each earlier day is ``path.<YYYY-MM-DD>`` (``.1``, ``.2`` when one day passed the size), kept
    ``keep_days`` days."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = int(float(max_file_size_mb) * 1024 * 1024)
    rotate = str(rotate).strip().lower()
    if rotate == "size":
        return RotatingFileHandler(path, maxBytes=max_bytes, backupCount=int(backup_count), encoding="utf-8")
    if rotate == "daily":
        return DailyFileHandler(path, max_bytes=max_bytes, keep_days=int(keep_days), today=today)
    raise ValueError(f"logging.rotate is {rotate!r}; use one of: {', '.join(ROTATIONS)}")


class DailyFileHandler(BaseRotatingHandler):
    """A new file at the first message of each day, and also when today's file reaches ``max_bytes`` (0 = no size limit)."""

    def __init__(self, path: Path, max_bytes: int, keep_days: int, today: Optional[Callable[[], _dt.date]] = None):
        self._today = today or _dt.date.today
        self.max_bytes, self.keep_days = max_bytes, keep_days
        super().__init__(str(path), "a", encoding="utf-8", delay=False)
        self._day = self._started(Path(self.baseFilename))

    def _started(self, path: Path) -> _dt.date:
        """The day the current file belongs to: when it was last written to, so a file of yesterday rotates at the first message."""
        try:
            return _dt.date.fromtimestamp(path.stat().st_mtime) if path.stat().st_size else self._today()
        except OSError:
            return self._today()

    def shouldRollover(self, record: logging.LogRecord) -> bool:
        if self._today() != self._day:
            return True
        if self.max_bytes and self.stream is not None:
            self.stream.seek(0, 2)
            return self.stream.tell() + len(self.format(record)) + 1 >= self.max_bytes
        return False

    def doRollover(self) -> None:
        if self.stream:
            self.stream.close()
            self.stream = None
        base = Path(self.baseFilename)
        if base.exists() and base.stat().st_size:
            target, n = base.with_name(f"{base.name}.{self._day.isoformat()}"), 0
            while target.exists():
                n += 1
                target = base.with_name(f"{base.name}.{self._day.isoformat()}.{n}")
            os.replace(base, target)
        self._day = self._today()
        self._remove_old(base)
        self.stream = self._open()

    def _remove_old(self, base: Path) -> None:
        oldest = self._today() - _dt.timedelta(days=self.keep_days)
        pattern = re.compile(re.escape(base.name) + r"\.(\d{4}-\d{2}-\d{2})(\.\d+)?$")
        for old in base.parent.iterdir():
            found = pattern.match(old.name)
            if found and _dt.date.fromisoformat(found.group(1)) < oldest:
                try:
                    old.unlink()
                except OSError:
                    pass
