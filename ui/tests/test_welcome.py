"""The start page (docs/design/d25-new-look.md): what the window shows while no document is open."""
from PySide6.QtWidgets import QPushButton

from test_reopen_tabs import files, start                   # noqa: F401 (fixtures)


def resume(page) -> list:
    return [b for b in page.findChildren(QPushButton) if b.objectName() == "resume"]


def test_an_empty_window_shows_it_and_a_document_takes_its_place(start, files, pump):       # noqa: F811
    window = start().main_window
    assert window.welcome.isVisible() and not window.tabs.isVisible() and resume(window.welcome) == []
    assert not window.welcome.again.isVisible()                                              # nothing to go on with yet
    window.open_document(str(files / "book.pdf"))
    assert window.tabs.isVisible() and not window.welcome.isVisible()
    window._close_tab(0)
    assert window.welcome.isVisible() and not window.tabs.isVisible()


def test_it_lists_what_was_read_last_with_the_place(start, files):                          # noqa: F811
    wm = start()
    for name in ("notes.txt", "book.pdf"):
        wm.recents.add(str(files / name))
    wm.recents.set_read_to(str(files / "book.pdf"), 4, 8)
    window = wm.main_window
    window._show_front()
    book, notes = resume(window.welcome)
    assert book.accessibleName() == "book.pdf, Read to page 4 of 8" and notes.accessibleName() == "notes.txt"
    book.click()
    assert window.tabs.isVisible() and window.tabs.currentWidget().current_path == str(files / "book.pdf")


def test_its_buttons_do_what_the_toolbar_does(start, monkeypatch):                          # noqa: F811
    window, asked = start().main_window, []
    monkeypatch.setattr(window, "_open_document", lambda: asked.append("file"))
    monkeypatch.setattr(window, "_open_link", lambda: asked.append("link"))
    window.welcome.open_button.click()
    window.welcome.link_button.click()
    assert asked == ["file", "link"]


def test_five_documents_at_most_and_only_files_that_are_there(start, files):                # noqa: F811
    wm = start()
    for i in range(8):
        (files / f"{i}.txt").write_text("x")
        wm.recents.add(str(files / f"{i}.txt"))
    (files / "7.txt").unlink()
    wm.main_window._show_front()
    assert [b.accessibleName() for b in resume(wm.main_window.welcome)] == ["6.txt", "5.txt", "4.txt", "3.txt", "2.txt"]
