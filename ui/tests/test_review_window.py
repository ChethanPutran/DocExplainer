"""The daily review in the app (docs/design/d13-daily-review.md, section 5)."""
import time
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import QObject, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

from doc_explainer_ui.gui.utils import clock
from doc_explainer_ui.gui.widgets.common.toolbar import MainToolbar
from doc_explainer_ui.gui.windows.review_window import OVERVIEW, QUESTION, ReviewWindow
from test_window_manager_windows import setup


def q(n, doc="d1"):
    return {"id": f"q{n}", "doc_id": doc, "title": "Book", "concept": f"idea {n}", "question": f"Question {n}?", "page": 3,
            "options": ["one", "two & three", "four", "five"]}


def result(correct=True):
    return {"correct": correct, "correct_index": 1, "explanation": "because", "page": 3, "passage": "the text"}


def in_front(w):
    for _ in range(5):                                                  # one request can get lost on a busy computer (ISS-0068)
        w.activateWindow()
        if QTest.qWaitForWindowActive(w, 2000):
            break
    assert w.isActiveWindow()                                           # shortcuts work in the active window only


@pytest.fixture
def window(qapp):
    w = ReviewWindow()
    w.asked, w.sent = [], []
    w.questions_wanted.connect(lambda have, anyway: w.asked.append((have, anyway)))
    w.answered.connect(lambda *a: w.sent.append(a))
    w.set_review({"due": 42, "today": 7, "next_due_at": None})
    w.show()
    in_front(w)
    yield w
    w.close()


def answer(w, key=Qt.Key.Key_2, correct=True):
    QTest.keyClick(w, key)
    QTest.keyClick(w, Qt.Key.Key_Return)
    w.show_result(w._questions[0]["id"], result(correct))


def test_the_window_says_how_much_there_is_for_today(window):
    assert window.headline.text() == "7 questions for today" and "35 more wait for the next days" in window.details.text()
    window.set_review({"due": 3, "today": 3})
    assert window.headline.text() == "3 questions for today" and window.anyway_button.isHidden()
    window.set_review({"due": 20, "today": 0})
    assert "20 more wait" in window.details.text() and window.start_button.isHidden() and window.anyway_button.isEnabled()
    window.set_review({"due": 0, "today": 0, "next_due_at": time.time() + 86400})
    assert window.details.text() == "The next review is tomorrow."
    window.set_review({"due": 0, "today": 0, "next_due_at": None})
    assert "first quiz answers" in window.details.text() and not window.anyway_button.isEnabled()


def test_a_session_with_the_keyboard_asks_for_the_next_questions_in_time(window):
    QTest.keyClick(window, Qt.Key.Key_Return)
    assert window.stack.currentIndex() == QUESTION and window.asked == [([], False)] and "Preparing" in window.question.text()
    window.add_questions([q(n) for n in range(5)])
    assert window.question.text() == "Question 0?" and window.source.text() == "idea 0, from “Book”, page 3" and window.count.text() == "1 of 7"
    assert window.group.button(1).words.text() == "two & three"

    QTest.keyClick(window, Qt.Key.Key_Return)                           # nothing chosen yet
    assert window.sent == [] and "1 to 4" in window.explanation.text()
    answer(window)
    assert window.sent == [("d1", "q0", 1)] and "Right" in window.verdict.text() and window.explanation.text() == "because"
    assert window.group.button(1).note.text() == "Right answer" and window.count.text() == "1 of 7" and window.bar.value() == 1
    QTest.keyClick(window, Qt.Key.Key_3)                                # too late to change it
    assert window.group.checkedId() == 1
    for _ in range(2):
        QTest.keyClick(window, Qt.Key.Key_Return)
        answer(window)
    assert window.asked[1:] == [(["q3", "q4"], False)]                  # two left: the next ones, while these are answered
    window.add_questions([q(5), q(6)])
    assert window.bar.maximum() == 7
    for _ in range(4):
        QTest.keyClick(window, Qt.Key.Key_Return)
        answer(window, correct=False)
    assert window.next_button.text() == "Finish" and len(window.asked) == 2 and "tomorrow" in window.verdict.text()
    done = []
    window.finished_session.connect(lambda: done.append(1))
    QTest.keyClick(window, Qt.Key.Key_Return)
    window.set_review({"due": 35, "today": 0})
    assert done and window.stack.currentIndex() == OVERVIEW and window.details.text().startswith("3 of 7 right.")


def item(n, doc="d1", days=0):
    return {"concept_id": f"c{n}", "name": f"idea {n}", "doc_id": doc, "title": "Book", "retention": 0.52, "p_known": 0.5, "last_seen": time.time() - days * 86400, "due": True}


def test_what_the_session_is_about_is_named_before_it_starts(window):
    def said():
        return [label.text() for label in window.coming.widget().findChildren(QLabel)]
    window.set_review({"due": 9, "today": 8, "items": [item(n, f"d{n % 2}", days=n) for n in range(9)]})
    assert window.details.text() == "From 2 documents: what you are about to forget. 1 more wait for the next days."
    assert "idea 5" in said() and "idea 6" not in said() and "and 2 more" in said() and "52%" in said()
    assert [t for t in said() if t.startswith("Book")][:3] == ["Book. Last practised today", "Book. Last practised yesterday", "Book. Last practised 2 days ago"]
    window.set_review({"due": 1, "today": 1, "items": [item(7)]})
    assert "idea 5" not in said() and "idea 7" in said()                # nothing is left of the list before
    window.set_review({"due": 0, "today": 0})
    assert window.coming.isHidden()


def test_a_wrong_answer_is_marked_beside_the_right_one(window):
    window.start_button.click()
    window.add_questions([{**q(1), "options": ["short", "a longer answer " * 30, "x", "y"]}])
    choices = window.group.buttons()
    QTest.qWait(30)
    assert choices[1].height() > 2 * choices[0].height()                # all of it can be read
    answer(window, Qt.Key.Key_1, correct=False)
    assert [b.note.text() for b in choices] == ["Your answer", "Right answer", "", ""] and not any(b.isEnabled() for b in choices)


def test_stopping_early_and_closing_end_the_session(window):
    window.start_button.click()
    window.stop_button.click()
    window.add_questions([q(1)])                                        # they come too late, and the service keeps them
    assert window.stack.currentIndex() == OVERVIEW and window._questions == []
    window.start_button.click()
    window.add_questions([q(1)])
    window.close()
    assert window.stack.currentIndex() == OVERVIEW


def test_a_problem_is_shown_and_can_be_tried_again(window):
    window.start_button.click()
    window.fetch_failed("The model is down")
    assert window.stack.currentIndex() == OVERVIEW and window.message.text() == "The model is down"
    window.start_button.click()
    window.add_questions([q(n) for n in range(3)])
    answer(window)
    window.fetch_failed("The model is down")                            # there are others to go on with
    assert window.explanation.text() == "because"
    for _ in range(2):
        QTest.keyClick(window, Qt.Key.Key_Return)
        answer(window)
    QTest.keyClick(window, Qt.Key.Key_Return)
    assert "Preparing" in window.question.text() or window._waiting                          # asked for again
    window.add_questions([q(9)])
    QTest.keyClick(window, Qt.Key.Key_1)
    QTest.keyClick(window, Qt.Key.Key_Return)
    window.set_error("No connection")
    assert window.explanation.text() == "No connection" and window.next_button.isEnabled()   # the answer can be sent again


def test_practising_anyway_is_one_round(window):
    window.set_review({"due": 0, "today": 0, "next_due_at": time.time() + 86400})
    window.anyway_button.click()
    assert window.asked == [([], True)]
    window.add_questions([q(1), q(2)])
    for _ in range(2):
        answer(window)
        QTest.keyClick(window, Qt.Key.Key_Return)
    assert window.stack.currentIndex() == OVERVIEW and len(window.asked) == 1


def test_the_toolbar_shows_the_number_for_today(qapp):
    def drawn():
        return bar.review_action.icon().pixmap(48).toImage()
    bar = MainToolbar()
    plain = drawn()
    bar.set_review_count(12)
    assert bar.review_action.text() == "Review (12)" and drawn() != plain       # also seen when there is no room for names
    bar.set_review_count(0)
    assert bar.review_action.text() == "Review" and drawn() == plain


def test_a_passage_of_any_document_is_shown_also_when_it_has_no_tab(qapp, pump):
    from doc_explainer_ui.gui.widgets.base.base_viewer import BaseDocumentViewer
    from doc_explainer_ui.gui.windows.main_window import MainWindow
    shown, opened = [], []

    class Viewer(BaseDocumentViewer):
        def __init__(self, doc_id, path):
            self.doc_id, self.current_path = doc_id, path

    class Window(QObject):
        go = MainWindow.show_source

        def __init__(self):
            super().__init__()
            self.current, self.open = Viewer("d1", "/a.pdf"), {"d1"}
            self.tabs = SimpleNamespace(currentWidget=lambda: self.current)
            self._show_citation = shown.append

        def focus_document(self, d):
            return d in self.open

        def open_document(self, path):
            opened.append(path)
            self.current = Viewer("", path)                     # its id comes from the service later
    window = Window()
    window.go("d1", "", {"page": 1})
    assert shown == [{"page": 1}] and not opened
    window.go("d2", "/b.pdf", {"page": 2})
    assert opened == ["/b.pdf"] and pump(lambda: shown[1:] == [{"page": 2}])


def test_the_review_goes_through_the_service(qapp, tmp_path, pump, monkeypatch):
    wm, server = setup(tmp_path)
    counts, shown, bodies = [], [], []

    class Review:
        def __call__(self, req):
            p = req.url.path
            if p == "/v1/review":
                bodies.append(dict(req.url.params))
                return httpx.Response(200, json={"due": 1, "today": 1, "items": [], "next_due_at": None})
            if p == "/v1/review/questions":
                return httpx.Response(200, json={"questions": [{**q(1), "concept_id": "c1", "difficulty": 0.5, "kind": "review"}]})
            if p == "/v1/documents/d1/quiz/q1/answer":
                return httpx.Response(200, json={**result(), "already_answered": False})
            if p == "/v1/review/export":
                return httpx.Response(200, json={"filename": "Doc Explainer - Anki.txt", "text": "#a\n\"b\r\nc\"\n", "cards": 2, "left_out": 1})
            return server(req)
    wm.client._http = httpx.Client(transport=httpx.MockTransport(Review()), base_url="http://test")
    wm.main_window.toolbar = SimpleNamespace(set_review_count=counts.append)
    wm.main_window.viewer_for = lambda d: object()
    wm.main_window.show_source = lambda *a: shown.append(a)
    wm.show_review()
    w = wm.review_window
    assert pump(lambda: counts == [1]) and w.headline.text() == "1 question for today" and bodies[0]["time_zone"] == clock.zone_name()
    w.start_button.click()
    assert pump(lambda: w.question.text() == "Question 1?")
    in_front(w)
    QTest.keyClick(w, Qt.Key.Key_2)
    QTest.keyClick(w, Qt.Key.Key_Return)
    assert pump(lambda: "Right" in w.verdict.text())
    w.where_button.click()
    assert shown == [("d1", "", {"page": 3, "passage": "the text"})]
    w.stop_button.click()
    target = tmp_path / "cards.txt"
    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getSaveFileName", lambda *a, **k: (str(target), ""))
    w.export_button.click()
    assert pump(lambda: "2 cards saved in cards.txt" in w.details.text()) and "1 concept without" in w.details.text()
    assert target.read_bytes() == b'#a\n"b\r\nc"\n'
    w.close()
