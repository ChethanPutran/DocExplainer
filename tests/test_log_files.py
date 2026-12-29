"""Log files do not grow without end: by size, or one file a day (ISS-0086)."""
import datetime as dt
import logging
import os
import time

import pytest

from doc_explainer.config import BackendConfig
from doc_explainer.config.log_files import DailyFileHandler, file_handler
from doc_explainer.config.logger import setup_logging


class Clock:
    def __init__(self, day):
        self.day = day

    def __call__(self):
        return self.day


def _write(handler, *messages):
    for m in messages:
        handler.emit(logging.LogRecord("t", logging.INFO, __file__, 1, m, None, None))
    handler.flush()


def test_size_keeps_the_newest_files_up_to_the_backup_count(tmp_path):
    h = file_handler(tmp_path / "app.log", "size", 200 / 1024 / 1024, 2, 14)
    _write(h, *(f"line {i} " + "x" * 40 for i in range(40)))
    h.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["app.log", "app.log.1", "app.log.2"]
    assert all(p.stat().st_size <= 250 for p in tmp_path.iterdir())


def test_daily_starts_a_new_file_each_day_and_names_the_old_one_by_its_day(tmp_path):
    clock = Clock(dt.date(2026, 12, 28))
    h = file_handler(tmp_path / "app.log", "daily", 10, 5, 14, today=clock)
    _write(h, "monday")
    clock.day = dt.date(2026, 12, 29)
    _write(h, "tuesday")
    h.close()
    assert (tmp_path / "app.log.2026-12-28").read_text().strip() == "monday"
    assert (tmp_path / "app.log").read_text().strip() == "tuesday"


def test_a_day_that_passes_the_size_gets_numbered_files_and_nothing_is_lost(tmp_path):
    clock = Clock(dt.date(2026, 12, 28))
    h = file_handler(tmp_path / "app.log", "daily", 100 / 1024 / 1024, 5, 14, today=clock)
    lines = [f"message {i:02d} " + "y" * 30 for i in range(12)]
    _write(h, *lines[:6])
    clock.day = dt.date(2026, 12, 29)
    _write(h, *lines[6:])
    h.close()
    names = sorted(p.name for p in tmp_path.iterdir())
    assert "app.log.2026-12-28" in names and "app.log.2026-12-28.1" in names and "app.log.2026-12-29" in names
    kept = "".join(p.read_text() for p in tmp_path.iterdir())
    assert all(line in kept for line in lines)
    assert all(p.stat().st_size <= 110 for p in tmp_path.iterdir())


def test_days_older_than_keep_days_are_removed_and_other_files_are_not(tmp_path):
    for name in ("app.log.2026-12-01", "app.log.2026-12-01.1", "app.log.2026-12-20", "http_logs.log.2026-12-01", "notes.txt"):
        (tmp_path / name).write_text("old")
    clock = Clock(dt.date(2026, 12, 28))
    h = file_handler(tmp_path / "app.log", "daily", 10, 5, 14, today=clock)
    _write(h, "today")
    clock.day = dt.date(2026, 12, 29)
    _write(h, "tomorrow")
    h.close()
    names = {p.name for p in tmp_path.iterdir()}
    assert "app.log.2026-12-01" not in names and "app.log.2026-12-01.1" not in names
    assert {"app.log.2026-12-20", "http_logs.log.2026-12-01", "notes.txt", "app.log.2026-12-28", "app.log"} <= names


def test_a_file_left_from_an_earlier_day_rotates_at_the_first_message(tmp_path):
    f = tmp_path / "app.log"
    f.write_text("from last week\n")
    last_week = time.mktime(dt.date(2026, 12, 20).timetuple()) + 3600
    os.utime(f, (last_week, last_week))
    h = DailyFileHandler(f, max_bytes=0, keep_days=30, today=Clock(dt.date(2026, 12, 29)))
    _write(h, "now")
    h.close()
    assert (tmp_path / "app.log.2026-12-20").read_text() == "from last week\n" and f.read_text().strip() == "now"


def test_an_unknown_rotation_is_an_error_that_names_the_choices(tmp_path):
    with pytest.raises(ValueError, match="size, daily"):
        file_handler(tmp_path / "app.log", "weekly", 10, 5, 14)


def test_the_settings_choose_the_rotation_of_the_service_log(tmp_path, monkeypatch):
    cfg = BackendConfig()
    assert (cfg.logging.rotate, cfg.logging.keep_days) == ("size", 14)
    monkeypatch.setenv("DOC_EXPLAINER_LOGGING_ROTATE", "daily")
    cfg = BackendConfig.load()
    cfg.logging.log_directory, cfg.logging.console_enabled = str(tmp_path), False
    setup_logging(cfg)
    try:
        assert any(isinstance(h, DailyFileHandler) for h in logging.getLogger().handlers)
    finally:
        for h in logging.getLogger().handlers[:]:
            logging.getLogger().removeHandler(h)
            h.close()
