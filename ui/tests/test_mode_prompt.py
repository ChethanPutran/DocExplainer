"""Opening a PDF with no reading mode chosen asks for one, once."""
from types import SimpleNamespace

import pytest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.utils.recent_files import RecentFiles
from doc_explainer_ui.gui.windows import main_window as mw
from doc_explainer_ui.gui.windows.mode_dialog import ModeDialog


def window(tmp_path, monkeypatch, answer):
    asked = []
    monkeypatch.setattr(mw, "ask_mode", lambda *a: asked.append(a[0]) or answer)
    recents = RecentFiles(tmp_path / "recent.json")
    config = UIConfig()
    config.indexing.mode = "ask"
    saved = []
    config.save = lambda *a: saved.append(config.indexing.mode)
    wm = SimpleNamespace(saved_mode=recents.mode_for, save_mode=recents.set_mode)
    return SimpleNamespace(config=config, window_manager=wm), asked, saved


def choose(w, path):
    return mw.MainWindow._index_mode(w, path)


def test_the_choice_is_asked_once_per_file_and_survives_a_restart(tmp_path, monkeypatch):
    w, asked, _ = window(tmp_path, monkeypatch, ("interactive", False))
    assert choose(w, "/x/a.pdf") == choose(w, "/x/a.pdf") == "interactive"
    assert asked == ["a.pdf"] and RecentFiles(tmp_path / "recent.json").mode_for("/x/a.pdf") == "interactive"


def test_for_every_document_becomes_the_setting(tmp_path, monkeypatch):
    w, asked, saved = window(tmp_path, monkeypatch, ("all", True))
    assert choose(w, "/x/a.pdf") == choose(w, "/x/b.pdf") == "all"
    assert asked == ["a.pdf"] and saved == ["all"]


def test_closing_the_question_is_not_remembered_and_other_files_are_not_asked(tmp_path, monkeypatch):
    w, asked, _ = window(tmp_path, monkeypatch, None)
    assert choose(w, "/x/a.pdf") == choose(w, "/x/a.pdf") == "as_read"
    assert choose(w, "/x/notes.md") == "all" and len(asked) == 2


@pytest.mark.parametrize("is_pdf,default", [(True, "interactive"), (False, "as_read")])
def test_the_dialog_offers_interactive_only_for_pdfs(qapp, is_pdf, default):
    dialog = ModeDialog("a", is_pdf, 10)
    assert dialog.mode() == default and dialog.buttons["interactive"].isEnabled() is is_pdf
