"""Every time on screen is in the reader's time zone."""
import datetime as dt
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QWidget

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.utils import clock
from doc_explainer_ui.gui.widgets.sidebar.chat_panel import ChatPanel
from doc_explainer_ui.gui.windows.jobs_window import describe
from doc_explainer_ui.gui.windows.library_window import LibraryWindow
from doc_explainer_ui.gui.windows.research_window import WeeklyChart
from doc_explainer_ui.gui.windows.settings_window import SettingsWindow

SPOKEN = dt.datetime(2024, 3, 5, 20, 30, tzinfo=dt.timezone.utc).timestamp()


@pytest.fixture(autouse=True)
def back_to_the_computers_zone(qapp):
    yield
    clock.set_zone(clock.AUTO)


def test_times_are_converted_and_the_day_can_change():
    clock.set_zone("Asia/Kolkata")
    assert clock.stamp("2026-12-25T20:30:00+00:00") == "26 Dec 2026, 02:00" and clock.at(SPOKEN).hour == 2
    clock.set_zone("America/New_York")
    assert clock.stamp("2026-12-25T20:30:00Z", seconds=True) == "25 Dec 2026, 15:30:00"
    assert clock.stamp("2026-07-01T20:30:00") == "1 Jul 2026, 16:30"                    # summer time; no zone means UTC
    assert clock.stamp("") == clock.stamp(None) == "" and clock.stamp("soon") == "soon"


def test_a_name_that_is_no_zone_falls_back_to_the_computers():
    clock.set_zone("Asia/Kolkata")
    for wrong in ("Mars/Base", "Asia", ""):
        clock.set_zone(wrong)
        assert clock.zone_name() == clock.computer_zone()
    assert "Asia/Kolkata" in clock.zones() and "UTC" in clock.zones() and clock.offset("Asia/Kolkata") == "UTC+05:30"


def test_the_windows_show_the_chosen_zone(monkeypatch):
    clock.set_zone("Asia/Kolkata")
    library = LibraryWindow()
    library.set_documents([{"doc_id": "d", "title": "T", "filename": "t.pdf", "uploaded_at": "2026-12-25T20:30:00+00:00"}])
    added = library.table.item(0, 2)
    assert added.text().startswith("26 Dec") and added.toolTip() == "26 Dec 2026, 02:00"
    text = describe({"state": "succeeded", "created_at": "2026-12-25T20:30:00+00:00", "finished_at": "2026-12-25T20:31:00+00:00"})
    assert "26 Dec 2026, 02:00:00" in text and "02:01:00" in text
    monkeypatch.setattr(clock, "now", lambda: dt.datetime(2026, 12, 28, 1, 0))             # Monday already here
    chart = WeeklyChart()
    chart.set_values([1, 2])
    assert chart.label(0) == "21 Dec"


def settings(config):
    return SettingsWindow(config, SimpleNamespace(get_theme_names=lambda: ["light"], set_theme=lambda _: None))


def test_the_zone_is_chosen_in_the_settings():
    config = UIConfig()
    window = settings(config)
    assert window.time_zone.currentData() == "auto" and clock.computer_zone() in window.time_zone.currentText()
    window.time_zone.setCurrentIndex(window.time_zone.findData("Europe/Paris"))
    window._collect()
    assert config.time.zone == "Europe/Paris" and settings(config).time_zone.currentData() == "Europe/Paris"
    window.time_zone.lineEdit().setText("Par")
    window.time_zone.lineEdit().editingFinished.emit()
    assert window.time_zone.currentText().startswith("Europe/Paris")                       # half a name is no choice


def test_a_new_zone_changes_the_messages_on_screen_at_once(qapp):
    clock.set_zone("Pacific/Apia")
    panel, asked = ChatPanel(), []
    panel._add_bubble("user", "hi", SPOKEN)
    wm = object.__new__(WindowManager)
    wm.config, wm.main_window = UIConfig(), SimpleNamespace(sidebar=SimpleNamespace(chat_panel=panel))
    wm.library_window, wm.research_window = QWidget(), None
    wm.library_window.show()
    wm.refresh_library = lambda: asked.append("library")
    for zone, shown in (("Asia/Kolkata", "6 Mar 2024, 02:00"), ("UTC", "5 Mar 2024, 20:30")):
        wm.config.time.zone = zone
        wm._apply_time_zone()
        assert panel.messages()[0].time.text() == shown and clock.zone_name() == zone
    wm._apply_time_zone()
    assert asked == ["library"] * 2                                                        # nothing changed the third time


def test_a_computer_whose_zone_has_no_name_sends_none(monkeypatch):
    monkeypatch.setattr(clock, "computer_zone", lambda: "IST-5:30")                      # as with TZ=IST-5:30
    assert clock.zone_name() == ""                                                       # the service would refuse the name
