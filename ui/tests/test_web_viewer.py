"""Web pages are shown by a browser engine, links open in the same tab, and the tutor follows. Uses a small site on this
computer: no network."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pymupdf
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.factories.viewer_factory import ViewerFactory
from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.models.signals import UISignals
from doc_explainer_ui.gui.utils.background import Background
from doc_explainer_ui.gui.utils.recent_files import RecentFiles
from doc_explainer_ui.gui.utils.terms import Terms
from doc_explainer_ui.gui.utils.url_download import SOURCE, download, source_of
from doc_explainer_ui.gui.widgets.viewers import HTMLViewer, web_viewer
from doc_explainer_ui.gui.widgets.viewers.term_hover import TermHover
from doc_explainer_ui.gui.windows import main_window as mw

pytestmark = pytest.mark.skipif(not web_viewer.available(), reason="no browser engine here")
LONG = "".join(f"<p>Paragraph {i} about nothing in particular.</p>" for i in range(60))
PAGES = {
    "/one": "<html><head><title>Page One</title></head><body><nav>Menu</nav><main><h1>Agents</h1><p>Agents act. The word energy is here."
            f"</p><a id=next href='/two'>next</a> <a id=file href='/paper.pdf'>paper</a> <a id=new target=_blank href='/two'>new</a>{LONG}"
            f"<h2>Memory<a href='#m'>#</a></h2><p>Agents remember. The word energy is here again.</p>{LONG}</main></body></html>",
    "/two": f"<html><head><title>Page Two</title></head><body><main><h1>Tools</h1><p>Tools do things.</p>{LONG}</main></body></html>",
    "/terms": "<html><head><title>Terms</title></head><body><main><h1>Terms</h1><p>We use <i>attention</i> <b id=m>masks</b> here.</p>"
              f"<p>An attention\nmask again, inattention masking not.</p>{LONG}<h2>Later</h2><p>End.</p></main></body></html>",
    "/app": "<html><head><title>App</title></head><body><main><h1>Start</h1><a id=go href='#'>go</a>" + LONG + "</main><script>"
            "document.getElementById('go').onclick = e => {e.preventDefault(); history.pushState({}, '', '/two'); document.title = 'Moved';"
            "document.querySelector('h1').textContent = 'Tools'}</script></body></html>",
}


@pytest.fixture(scope="module")
def site():
    pdf = pymupdf.open()
    pdf.new_page()
    paper = pdf.tobytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/old":
                self.send_response(302)
                self.send_header("Location", "/one")
                self.end_headers()
                return
            body = paper if self.path == "/paper.pdf" else PAGES.get(self.path, "").encode()
            self.send_response(200 if body else 404)
            self.send_header("Content-Type", "application/pdf" if self.path == "/paper.pdf" else "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def show(qapp, pump, site, tmp_path):
    made = []

    def make(page):
        path = download(site + page, tmp_path / "downloads", 5)
        viewer = ViewerFactory.create_viewer(path, signals=UISignals())
        viewer.resize(800, 600)
        viewer.show()
        assert viewer.load(path)
        made.append(viewer)
        assert pump(lambda: viewer._headings and viewer._height, timeout=20)         # two answers of the page, in either order
        return viewer

    yield make
    for viewer in made:
        viewer.clear()
        viewer.deleteLater()
    pump(lambda: False, timeout=0.1)


def js(viewer, pump, code):
    got = []
    viewer.page.runJavaScript(code, 0, got.append)
    assert pump(lambda: got)
    return got[0]


def click(v, pump, name):
    """A real click: the engine does not go back to a page on which there was none."""
    x, y = js(v, pump, f"(() => {{const b = document.getElementById('{name}').getBoundingClientRect(); return `${{b.left + 3}} ${{b.top + 5}}`}})()").split()
    QTest.mouseClick(v.web.focusProxy(), Qt.MouseButton.LeftButton, pos=QPoint(int(float(x)), int(float(y))))


def test_only_pages_from_the_web_use_the_browser_engine(qapp, tmp_path, site):
    own = tmp_path / "mine.html"
    own.write_text("<h1>Mine</h1>")
    assert isinstance(ViewerFactory.create_viewer(str(own)), HTMLViewer)
    path = download(site + "/old", tmp_path / "d", 5)
    assert source_of(path) == site + "/one"                                            # where the link really led
    (tmp_path / "d").joinpath(next((tmp_path / "d").iterdir()).name, SOURCE).unlink()     # saved by an earlier version
    assert download(site + "/one", tmp_path / "d", 5) and source_of(download(site + "/old", tmp_path / "d", 5)) == site + "/old"


def test_contents_position_and_sections_come_from_the_live_page(show, pump):
    v = show("/one")
    assert [(i.title, i.depth) for i in v.outline()] == [("Agents", 1), ("Memory", 2)]
    assert v.section_at_position([(1, "Agents"), (2, "Memory")]) == 1
    assert v.go_to_section(1, "Memory") and pump(lambda: v.place() >= v.outline()[1].place)
    assert v.section_at_position([(1, "Agents"), (2, "Memory")]) == 2
    here = v.place()
    v.go_to_place((400,))
    assert pump(lambda: abs(v.place()[0] - 400) < 3)
    v.go_to_place(here)
    assert pump(lambda: abs(v.place()[0] - here[0]) < 3)
    assert v.find("Agents REMEMBER") and not v.find("Agents REMEMBER", case_sensitive=True) and not v.find("no such words")


def select_second_energy(v, pump):
    js(v, pump, "const p=[...document.querySelectorAll('p')].filter(p=>p.textContent.includes('energy'))[1].firstChild;"
                "const r=document.createRange(); const at=p.data.indexOf('energy'); r.setStart(p,at); r.setEnd(p,at+6);"
                "getSelection().removeAllRanges(); getSelection().addRange(r); 1")
    assert pump(lambda: v.get_selected_text() == "energy")


def test_a_highlight_is_on_the_words_that_were_selected_and_is_kept(show, pump):
    v = show("/one")
    select_second_energy(v, pump)
    v.highlight_selection("green")
    assert pump(lambda: v.highlights()) and v.highlights()[0]["text"] == "energy"

    again, where = show("/one"), []
    assert again.highlights() == v.highlights()                                        # read from the disk
    again._run("ranges.map(([i, r]) => r.startContainer.data).join('|')", where.append)
    assert pump(lambda: where) and where == ["Agents remember. The word energy is here again."]     # the second one, not the first
    again.remove_highlight(0)
    assert again.highlights() == []


def test_a_selection_says_which_section_a_question_is_about(show, pump):
    v = show("/one")
    select_second_energy(v, pump)
    assert pump(lambda: v.section_at_position([(1, "Agents"), (2, "Memory")]) == 2)       # although the top of the page is on screen


def test_links_stay_in_the_tab_and_files_get_their_own(show, pump, site):
    v, left, stayed, files = show("/one"), [], [], []
    v.left_page.connect(lambda: left.append(v.url()))
    v.navigated.connect(stayed.append)
    v.link_requested.connect(files.append)
    click(v, pump, "file")
    assert pump(lambda: files == [site + "/paper.pdf"]) and left == []
    click(v, pump, "next")
    assert pump(lambda: stayed == [site + "/two"]) and left == [site + "/two"]
    assert pump(lambda: [i.title for i in v.outline()] == ["Tools"]) and v.back_button.isEnabled()
    v.back_button.click()
    assert pump(lambda: v.forward_button.isEnabled())
    assert pump(lambda: stayed == [site + "/two", site + "/one"])
    click(v, pump, "new")
    assert pump(lambda: files == [site + "/paper.pdf", site + "/two"]) and v.url() == site + "/one"


def test_a_site_that_changes_pages_with_a_script_is_followed_too(show, pump, site):
    v, stayed = show("/app"), []
    v.navigated.connect(stayed.append)
    js(v, pump, "document.getElementById('go').click(); 1")
    assert pump(lambda: stayed == [site + "/two"]) and pump(lambda: [i.title for i in v.outline()] == ["Tools"])


def test_without_a_connection_the_saved_copy_is_shown(qapp, pump, tmp_path):
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "Page.html").write_text("<html><body><h1>Saved words</h1></body></html>")
    (folder / SOURCE).write_text("http://127.0.0.1:9/page")                             # nothing answers there
    v = ViewerFactory.create_viewer(str(folder / "Page.html"), signals=UISignals())
    v.show()
    v.load(str(folder / "Page.html"))
    assert pump(lambda: [i.title for i in v.outline()] == ["Saved words"], timeout=20) and "Saved copy" in v.address.text()
    assert v.url() == "http://127.0.0.1:9/page"
    v.clear()


def test_a_page_that_was_put_away_keeps_its_highlights_when_the_site_moved_it(show, pump, site, monkeypatch, tmp_path):
    monkeypatch.setattr("doc_explainer_ui.gui.widgets.viewers.highlights.HighlightStore.folder", tmp_path / "highlights")
    v = show("/one")
    v._highlights = [{"start": 0, "end": 6, "text": "Agents", "before": "", "color": "green"}]
    v._changed()
    state = v.state()
    state.url = site + "/one?lang=en"                       # where a script of the site led; the copy names the first address
    for run, kept in ((object(), 1), (None, 0)):            # None: a page without a copy, reached by a link
        state.run = run
        back = ViewerFactory.create_viewer(state.path, signals=UISignals())
        assert back.restore(state) and back.url() == state.url
        assert len(back.highlights()) == kept and (back._store is not None) == bool(kept)
        back.clear()
        back.deleteLater()


def test_a_page_stays_while_its_copy_is_fetched_although_an_earlier_one_arrives(qapp):
    asked, tabs = {}, SimpleNamespace(indexOf=lambda v: 0)
    window = SimpleNamespace(tabs=tabs, window_manager=SimpleNamespace(
        download_document_async=lambda url, on_done, on_error: asked.update({url: on_error})))
    viewer = SimpleNamespace(url=lambda: "other", saving="")
    mw.MainWindow._follow_page(window, viewer, "https://a")
    mw.MainWindow._follow_page(window, viewer, "https://b")
    asked["https://a"](OSError("late"))
    assert viewer.saving == "https://b"
    asked["https://b"](OSError("gone"))
    assert not viewer.saving


def test_the_tab_becomes_the_document_of_the_page_that_was_followed(qapp, pump, site, tmp_path):
    config = UIConfig()
    config.voice.enabled = config.voice.output_enabled = False
    config.cache.location = str(tmp_path / "cache")
    wm = object.__new__(WindowManager)
    wm.logger, wm.config, wm._bg = SimpleNamespace(info=lambda *a: None), config, Background()
    wm._paper_files = {}
    wm.recents, registered, shown = RecentFiles(tmp_path / "recent.json"), [], []
    wm.register_document_async = lambda p, **k: registered.append((p, k))
    wm.show_document, wm.load_sections = shown.append, lambda *a: None
    wm.main_window = w = mw.MainWindow(wm, SimpleNamespace(toggle_theme=lambda: None), SimpleNamespace(register_action=lambda *a, **k: None),
                                       None, UISignals(), config)
    w.show()
    w.open_link(site + "/one")
    assert pump(lambda: registered, timeout=20)
    viewer = w.tabs.widget(0)
    first, options = registered[0]
    assert options["build_graph"] is True and pump(lambda: viewer._headings, timeout=20)
    options["on_done"]("d1")
    assert shown[-1] == "d1" and w.sidebar.available

    js(viewer, pump, "document.getElementById('next').click(); 1")
    assert pump(lambda: viewer.doc_id == "") and not w.sidebar.available                # the old page's tutor is gone at once
    options["on_done"]("d1")                                                           # a late answer for the page before
    assert viewer.doc_id == ""
    assert pump(lambda: len(registered) == 2, timeout=20)
    second, options = registered[1]
    assert second != first and options["build_graph"] is False and w.tabs.count() == 1     # following links never costs model calls
    options["on_done"]("d2")
    assert viewer.doc_id == "d2" and viewer.current_path == second and w.tabs.tabText(0) == "Page Two.html"
    assert wm.recents.open_tabs()[0][0][0] == second                                    # reopened there next time
    w.close()
    pump(lambda: False, timeout=0.1)


def test_closing_a_page_and_leaving_the_app_does_not_crash(tmp_path, site):
    """In a process of its own, because the crash came when Python ended."""
    path = download(site + "/one", tmp_path / "d", 5)
    code = ("import sys; from PySide6.QtCore import Qt, QTimer; from PySide6.QtWidgets import QApplication\n"
            "QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts); app = QApplication([])\n"
            "from doc_explainer_ui.gui.widgets.viewers.web_viewer import WebViewer\n"
            "v = WebViewer(); v.show(); v.load(sys.argv[1]); QTimer.singleShot(1500, app.quit); app.exec()\n"
            "v.clear(); v.deleteLater(); app.processEvents(); print('left')")
    done = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "left" in done.stdout, done.stderr[-500:]


def test_the_source_of_an_answer_is_marked_on_the_live_page(show, pump):
    v, answers = show("/one"), []
    v.show_passage(1, "Agents remember. The word energy is here again.", "The word energy is here again.", answers.append)
    assert pump(lambda: answers) and answers == [True]
    marked = "['dx-cited-0', 'dx-cited-1'].map(n => [...(CSS.highlights.get(n) || [])].map(String).join()).join('|')"
    assert js(v, pump, marked) == "Agents remember. The word energy is here again|The word energy is here again"
    assert js(v, pump, "scrollY") > 500 and v.highlights() == []
    v.show_passage(1, "Nobody wrote this sentence on the page.", "", answers.append)
    assert pump(lambda: len(answers) == 2) and answers[1] is False


def test_a_source_asked_for_while_the_page_loads_is_marked_afterwards(show, pump):
    v, answers = show("/one"), []
    headings, v._headings, v._text = v._headings, [], ""
    v.show_passage(1, "Agents remember. The word energy is here again.", "", answers.append)
    assert not pump(lambda: answers, timeout=0.3)
    v._read_contents()
    assert pump(lambda: answers) and answers == [True] and v._headings == headings


# ----------------------------------------------------------------------------- notes on web pages (D20)
def note(v, pump, words):
    assert v.add_note() and pump(lambda: v._note_window)
    v._note_window.edit.insertPlainText(words)
    assert v.close_note()


def spot(v, pump, code):
    """The middle of the first rectangle of a range, as a point of the web widget."""
    x, y = js(v, pump, f"(() => {{const b = {code}; return `${{b.left + b.width / 2}} ${{b.top + b.height / 2}}`}})()").split()
    return QPoint(round(float(x) * v.web.zoomFactor()), round(float(y) * v.web.zoomFactor()))


SECOND = "[...document.querySelectorAll('p')].filter(p => p.textContent.includes('energy'))[1]"


@pytest.mark.parametrize("zoom", [1.0, 1.5])
def test_a_note_on_a_web_page_is_kept_and_opens_with_a_click_next_to_its_words(show, pump, zoom):
    v = show("/one")
    v.set_zoom(zoom)
    v.go_to_section(1, "Memory")
    select_second_energy(v, pump)
    note(v, pump, "look this up")
    assert [(h["text"], h["note"]) for h in v._store.load()] == [("energy", "look this up")] and "box" not in v.highlights()[0]
    js(v, pump, "getSelection().removeAllRanges(); 1")
    v._asked = None
    v._run("ranges.length", lambda n: setattr(v, "_asked", n))
    assert pump(lambda: v._asked == 1)

    v._run("box(0)", lambda b: setattr(v, "_asked", b))
    assert pump(lambda: isinstance(v._asked, str))
    left, top, width, height = json.loads(v._asked)
    words = QPoint(round((left + width / 2) * zoom), round((top + height / 2) * zoom))
    QTest.mouseClick(v.web.focusProxy(), Qt.MouseButton.LeftButton, pos=words + QPoint(0, 80))
    pump(lambda: v._note_window, timeout=0.5)
    assert v._note_window is None                                                      # beside the words nothing opens
    QTest.mouseClick(v.web.focusProxy(), Qt.MouseButton.LeftButton, pos=words)
    assert pump(lambda: v._note_window) and v._note_window.edit.toPlainText() == "look this up"
    beside = v.web.mapTo(v, words) - v._note_window.geometry().topLeft()
    assert -40 * zoom < beside.x() < 60 * zoom or v._note_window.geometry().right() >= v.width() - 2
    assert min(abs(beside.y()), abs(beside.y() - v._note_window.height())) < 40 * zoom


def test_the_page_is_not_told_what_the_reader_wrote(show, pump, monkeypatch):
    v, calls = show("/one"), []
    run = v._run
    monkeypatch.setattr(v, "_run", lambda call, then=None: calls.append(call) or run(call, then))
    select_second_energy(v, pump)
    note(v, pump, "SECRET thought")
    assert any(c.startswith("paint(") and '"words": true' in c for c in calls) and not any("SECRET" in c for c in calls)


def test_a_note_on_a_page_that_changed_is_found_again_or_said_to_be_lost(show, pump):
    from doc_explainer_ui.gui.widgets.common.notes_list import NotesList
    v = show("/one")
    select_second_energy(v, pump)
    note(v, pump, "one")
    v._highlights.append({"id": "2", "start": 5, "end": 60, "color": "blue", "before": "",
                          "text": "Agents  remember. The word \u201cenergy\u201d is here again."})       # other spaces and quotes
    v._highlights.append({"id": "3", "start": 5, "end": 60, "color": "blue", "before": "", "text": "These words were taken away.", "note": "mine"})
    listed = NotesList()
    listed.set_viewer(v)
    v.highlights_changed.connect(listed.refresh)
    v._repaint_highlights()
    assert pump(lambda: v._lost == {"3"})
    texts = [listed.list.item(i).text() for i in range(listed.list.count())]
    assert len(texts) == 3 and ["place not found" in t for t in texts].count(True) == 1 and "mine" in next(t for t in texts if "not found" in t)


def test_the_list_leads_to_the_words_on_a_web_page(show, pump):
    v = show("/one")
    select_second_energy(v, pump)
    v.highlight_selection()
    assert pump(lambda: v.highlights())
    js(v, pump, "scrollTo(0, 0); 1")
    assert pump(lambda: v._y < 5)
    v.go_to_highlight(v.highlights()[0])
    assert pump(lambda: v._y > 300)


def test_a_bookmark_on_a_web_page_is_the_text_under_the_pointer(show, pump):
    v = show("/one")
    at = spot(v, pump, "document.querySelector('p').getClientRects()[0]")
    v.add_bookmark(QPoint(30, at.y()))
    assert pump(lambda: v.highlights())
    (item,) = v._store.load()
    assert item["bookmark"] and item["text"] == "Agents act. The word energy is here." and "color" not in item


def test_leaving_a_page_keeps_the_note_that_is_being_written(show, pump, site):
    v = show("/one")
    store = v._store
    select_second_energy(v, pump)
    assert v.add_note() and pump(lambda: v._note_window)
    v._note_window.edit.insertPlainText("half a")
    js(v, pump, "document.getElementById('next').click(); 1")
    assert pump(lambda: v.url() == site + "/two")
    assert store.load()[0]["note"] == "half a" and v.highlights() == [] and v._note_window is None


def test_a_page_whose_copy_is_not_there_yet_takes_no_note(show, pump, monkeypatch):
    v, told = show("/one"), []
    monkeypatch.setattr(v, "_tell", told.append)
    select_second_energy(v, pump)
    v._store = None
    v.add_note()
    assert pump(lambda: told) and v._note_window is None


def test_the_saved_pdf_of_a_page_has_its_notes_at_the_end(show, pump, tmp_path):
    v = show("/one")
    select_second_energy(v, pump)
    v._highlights.append({"id": "2", "start": 5, "end": 60, "color": "blue", "before": "", "text": "Agents remember.", "note": "do they?"})
    v.export_highlighted(str(tmp_path / "page.pdf"))
    assert pump(lambda: (tmp_path / "page.pdf").exists() and (tmp_path / "page.pdf").stat().st_size, timeout=20)
    with pymupdf.open(tmp_path / "page.pdf") as out:
        assert "do they?" in out[-1].get_text() and any("[1]" in p.get_text() for p in list(out)[:-1])


# ----------------------------------------------------------------------------- definitions of terms (D18)
def test_a_page_says_which_word_is_under_the_pointer_and_shows_its_terms(show, pump):
    v = show("/terms")
    where = json.loads(js(v, pump, "JSON.stringify((() => {const b = document.getElementById('m').getBoundingClientRect(); return [b.left, b.top, b.width, b.height]})())"))
    middle = QPoint(int(where[0] + where[2] / 2), int(where[1] + where[3] / 2))
    got = []
    v.words_at(v.web.mapToGlobal(middle), lambda *a: got.append(a))
    assert pump(lambda: got)
    words, index, rect = got[0]
    assert words[index - 1:index + 2] == ["attention", "masks", "here."] and rect.contains(v.web.mapToGlobal(middle))
    terms = Terms([{"name": "attention mask", "aliases": ["C++ (x"], "definition": "", "p_known": 0.1}])
    assert terms.at(words, index).term["name"] == "attention mask"
    v.words_at(v.web.mapToGlobal(QPoint(int(where[0]), int(where[1] + where[3] + 14))), lambda *a: got.append(a))          # below the line
    assert pump(lambda: len(got) == 2) and got[1] == (None,)

    v.set_terms(terms)
    count = []
    run = v._run
    v._run = lambda call, then=None: run(call, count.append if call.startswith("terms(") else then)
    v.show_terms(True)
    assert pump(lambda: count) and count == [2]
    v.show_terms(False)
    assert pump(lambda: len(count) == 2) and count[1] == 0
    assert v.last_section_in_sight([(1, "Terms"), (7, "Later")]) == 1


def test_resting_on_a_term_of_a_page_opens_the_window(show, pump, monkeypatch):
    v = show("/terms")
    v.set_terms(Terms([{"name": "attention mask", "aliases": [], "definition": "Hides words.", "p_known": 0.1}]))
    where = json.loads(js(v, pump, "JSON.stringify((() => {const b = document.getElementById('m').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]})())"))
    at = QPoint(int(where[0]), int(where[1]))
    monkeypatch.setattr(TermHover, "pointer", lambda self: v.web.mapToGlobal(at))
    QTest.mouseMove(v.web.focusProxy(), at - QPoint(3, 0))
    QTest.mouseMove(v.web.focusProxy(), at)
    assert pump(lambda: v.hover.window is not None, 5) and "Hides words." in v.hover.window.label.text()
    v.hover.stop()
