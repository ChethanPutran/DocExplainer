"""Placing a paper in the app, the areas and the map (docs/design/d21-place-papers.md)."""
import json
from types import SimpleNamespace

import httpx
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QInputDialog, QLabel, QMessageBox, QPushButton

from doc_explainer_ui.gui.utils.map_layout import HEIGHT, WIDTH, by_change, by_prerequisites, year_of
from doc_explainer_ui.gui.utils.reading_clock import ReadingClock
from doc_explainer_ui.gui.windows.place_window import AreasDialog, PlaceWindow
from doc_explainer_ui.gui.windows.research_window import MAP, ResearchWindow
from test_research_ui import heard, paper, progress
from test_service_actions import make_wm

AREAS = [{"id": "arch", "name": "Architectures", "question": "How?", "search": "x"}, {"id": "phys", "name": "Physical AI", "question": "Where?", "search": ""}]
ATT = paper("a", "Attention", year=2017, areas=["arch"], contribution="new_architecture", placed=True)
S4 = paper("s", "S4", arxiv_id="2111.00396", areas=["arch"], contribution="", placed=True)
MAMBA = paper("m", "Mamba", doc_id="d", arxiv_id="2312.00752", areas=[], contribution="", placed=False)
LOST = paper("l", "Nobody's paper", areas=[], contribution="", placed=False)
PAPERS = [ATT, S4, MAMBA, LOST]
RELATIONS = [{"paper_id": "s", "earlier_id": "a", "relation": "replaces", "change": "near-linear", "quote": "", "page": 0, "source": "ai"},
             {"paper_id": "m", "earlier_id": "s", "relation": "improves", "change": "chooses what to remember", "quote": "", "page": 0, "source": "ai"}]
FOUND = {"areas": ["arch"], "kind": "modified_architecture", "kind_reason": "Changes <S4>", "own_names": ["Mamba"], "has_references": True, "outdated": False, "at": 1.0,
         "idea": {"value": "It chooses.", "quote": "selective <b>", "page": 3, "section": "Method"},
         "equation": {"latex": r"h_t = A h_{t-1}", "meaning": "One step", "quote": "", "page": 0, "section": ""},
         "earlier": [{"title": "S4 long title", "relation": "improves", "change": "chooses", "quote": "q", "page": 2, "section": "", "paper_id": "s"},
                     {"title": "Hungry Hippos", "relation": "combines", "change": "one block", "quote": "", "page": 0, "section": "", "paper_id": ""}]}


def placement(**more):
    return {"paper_id": "m", "state": "none", "guess": None, "found": None, "final": None, "relations": [], "abstract": "About state.", **more}


def window(qapp, placed=None, of=MAMBA):
    w = PlaceWindow()
    w.set_placement(of, placed or placement(), AREAS, PAPERS)
    return w


def button(w, text, last=False):
    return [b for b in w.findChildren(QPushButton) if b.text() == text and not b.isHidden()][-1 if last else 0]


def words(w):
    return " | ".join(label.text() for label in w.found_body.findChildren(QLabel) if not label.isHidden())


# ----------------------------------------------------------------------------- the form
def test_a_guess_is_needed_or_skipped_and_nothing_is_asked_by_itself(qapp):
    w = window(qapp)
    asked = []
    w.compare_requested.connect(lambda g, again: asked.append((g, again)))
    w.compare.click()
    assert asked == [] and "guess first" in w.status.text()
    w.idea.setPlainText("It forgets")
    w.area_boxes[0].setCurrentIndex(1)
    w.add_relation({"earlier_id": "s", "relation": "improves", "change": "x"})
    w.add_relation()                                                    # left empty: does not count
    w.compare.click()
    assert asked == [({"areas": ["arch"], "kind": "", "idea": "It forgets", "earlier": [{"earlier_id": "s", "relation": "improves", "change": "x"}]}, False)]
    assert not w.compare.isEnabled() and not w.skip.isEnabled() and not w.save.isEnabled()      # one request at a time
    w.set_done()
    w.skip.click()
    assert asked[1] == (None, False)
    assert not any(b.autoDefault() for b in w.findChildren(QPushButton))                       # Enter costs nothing


def test_what_was_found_stands_beside_the_guess_and_is_taken_by_click(qapp):
    guess = {"areas": ["phys"], "kind": "modified_architecture", "idea": "It forgets", "earlier": [], "skipped": False}
    w = window(qapp, placement(state="guessed", guess=guess))
    w.idea.setPlainText("It forgets, I think")
    w.set_placement(MAMBA, placement(state="found", guess=guess, found=FOUND), AREAS, PAPERS, keep_mine=True)
    assert w.idea.toPlainText() == "It forgets, I think" and w.value()["areas"] == ["phys"]    # nothing was taken over
    shown = words(w)
    assert "Your guess: Physical AI" in shown and "The same as your guess." in shown and "Uses the paper's own name: Mamba" in shown
    assert "Changes &lt;S4&gt;" in shown and "Not among your papers" in shown and "Quote not found" in shown and "Improves “S4”" in shown
    takes = [b for b in w.found_body.findChildren(QPushButton) if b.text().startswith(("Use this", "Add"))]
    assert len(takes) == 6
    for b in takes + takes[-2:]:                                        # the last two again: no second row
        b.click()
    v = w.value()
    assert (v["areas"], v["kind"], v["idea"], v["equation"]) == (["arch"], "modified_architecture", "It chooses.", r"h_t = A h_{t-1}")
    assert v["relations"] == [{"earlier_id": "s", "relation": "improves", "change": "chooses", "quote": "q", "page": 2, "source": "ai"},
                              {"title": "Hungry Hippos", "relation": "combines", "change": "one block", "quote": "", "page": 0, "source": "ai"}]
    went = heard(w.source_requested)
    button(w, "page 3").click()
    assert went == [({"page": 3, "passage": "selective <b>", "sentence": "selective <b>", "section": "Method"},)] or went[0]["page"] == 3


def test_a_link_pointed_at_another_paper_loses_its_quote(qapp):
    w = window(qapp)
    row = w.add_relation({"earlier_id": "s", "relation": "improves", "change": "c", "quote": "q", "page": 2, "source": "ai"})
    row.paper.setCurrentIndex(row.paper.findData("a"))
    assert row.value() == {"earlier_id": "a", "relation": "improves", "change": "c", "quote": "", "page": 0, "source": "user"}


def test_a_saved_placement_opens_as_it_was_and_an_unopened_paper_can_be_placed(qapp):
    final = {"areas": ["phys", "arch"], "kind": "survey", "idea": "mine", "equation": "x", "at": 1.0}
    w = window(qapp, placement(state="placed", final=final, relations=[RELATIONS[1]]))
    v = w.value()
    assert (v["areas"], v["kind"], v["idea"]) == (["phys", "arch"], "survey", "mine") and v["relations"][0]["earlier_id"] == "s"
    w = window(qapp, placement(paper_id="l", abstract=""), LOST)
    assert w.compare.isHidden() and w.skip.isHidden() and w.save.isEnabled() and button(w, "Open the paper")


def test_changes_are_not_lost_by_closing(qapp, monkeypatch):
    w = window(qapp)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(1) or QMessageBox.StandardButton.Cancel)
    w.show()
    w.idea.setPlainText("precious")
    w.reject()
    assert asked == [1] and w.isVisible() and w.idea.toPlainText() == "precious"
    w.saved()
    w.close()
    assert asked == [1] and not w.isVisible()


# ----------------------------------------------------------------------------- the areas
def test_an_area_with_papers_asks_where_they_go(qapp, monkeypatch):
    d = AreasDialog([*AREAS, {"id": "sys", "name": "Systems", "question": "", "search": ""}], {"arch": 3, "sys": 1})
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a: ("Architectures", True))
    d.table.setCurrentCell(2, 0)
    d._remove()                                                         # systems -> architectures
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a: ("Physical AI", True))
    d.table.setCurrentCell(0, 0)
    d._remove()                                                         # architectures, with what came to it -> physical
    d._add({"name": "Memory"})
    areas, moved = d.value()
    assert [(a["id"], a["name"]) for a in areas] == [("phys", "Physical AI"), ("", "Memory")] and moved == {"arch": "phys", "sys": "phys"} and d.wrong() == ""
    d._add({"name": "memory"})
    assert "same name" in d.wrong()


# ----------------------------------------------------------------------------- the map
def test_years_from_left_to_right_and_areas_from_top_to_bottom():
    lay = by_change([*PAPERS, paper("n", "Another", year=2017, areas=["phys"])], RELATIONS, AREAS)
    assert [c[0] for c in lay.columns] == ["2017", "2021", "2023"] and [r[0] for r in lay.rows] == ["Architectures", "Physical AI", "No area yet"]
    assert lay.at["a"][0] < lay.at["s"][0] < lay.at["m"][0] and lay.at["a"][1] < lay.at["n"][1] < lay.at["m"][1]
    assert lay.left_out == 1 and "l" not in lay.at and year_of(LOST) == 0
    lay = by_change([S4, paper("x", "No year")], [{"paper_id": "s", "earlier_id": "x"}], AREAS)     # an earlier work, added by its title
    assert [c[0] for c in lay.columns] == ["Year not known", "2021"] and lay.at["x"][0] < lay.at["s"][0]
    assert by_change([LOST], [], AREAS).at == {}


def test_prerequisites_stand_left_of_what_needs_them():
    lay = by_prerequisites(PAPERS, [("s", "a"), ("m", "s"), ("m", "a"), ("m", "gone")])
    assert lay.at["a"][0] < lay.at["s"][0] < lay.at["m"][0] and lay.left_out == 1


def test_two_hundred_papers_do_not_overlap(qapp):
    many = [paper(f"p{i}", f"Paper {i}", year=2015 + i % 12, areas=[AREAS[i % 2]["id"]]) for i in range(200)]
    lines = [{"paper_id": f"p{i}", "earlier_id": f"p{i - 1}", "relation": "improves", "change": f"change {i}"} for i in range(1, 200)]
    lay = by_change(many, lines, AREAS)
    boxes = [QRectF(x, y, WIDTH, HEIGHT) for x, y in lay.at.values()]
    assert len(boxes) == 200 and not any(a.intersects(b) for i, a in enumerate(boxes) for b in boxes[:i])
    w = research(many, lines)
    w.resize(1100, 700)
    w.show()
    assert not w.map.grab().isNull() and w.map.texts() == []            # too many lines for their texts
    w.map.select("p5")
    assert sorted(" ".join(t) for _, t in w.map.texts()) == ["change 5", "change 6"]


def research(papers=PAPERS, relations=RELATIONS, dependencies=()):
    w = ResearchWindow()
    w.set_data(list(papers), list(dependencies), [], [{"id": "k", "name": "K", "paper_ids": ["a", "s"], "objective": "", "target_date": "", "recommended_order": ["a", "s"],
                                                       "read_first": {}, "progress": progress()}], progress(), relations, AREAS)
    w.tabs.setCurrentIndex(MAP)
    return w


def test_the_map_shows_selects_and_leads_on(qapp):
    w = research(dependencies=[{"paper_id": "m", "prerequisite_id": "a", "state": "accepted", "strength": "required"},
                               {"paper_id": "l", "prerequisite_id": "a", "state": "suggested", "strength": "required"}])
    assert set(w.map.papers) == {"a", "s", "m"} and "1 not placed yet" in w.map_summary.text() and not w.map_place.isEnabled()
    boxes = [QRectF(x, y, WIDTH, HEIGHT) for x, y in w.map._layout.at.values()]
    assert len(w.map.texts()) == 2 and not any(t.intersects(b) for t, _ in w.map.texts() for b in boxes)       # texts cover no paper
    w.map.select("s")
    assert "near-linear" in w.map_about.text() and "chooses what to remember" in w.map_about.text() and w._selected()["id"] == "s"
    asked = heard(w.place_requested)
    w.map_place.click()
    assert len(asked) == 1
    w.set_data(PAPERS, [], [], [], progress(), RELATIONS, AREAS)        # everything is loaded afresh after each change
    assert w.map.selected_id() == "s"
    w = research(dependencies=[{"paper_id": "m", "prerequisite_id": "a", "state": "accepted", "strength": "required"}])
    w.map_mode.setCurrentIndex(1)
    assert set(w.map.papers) == {"a", "m"} and "2 without a link" in w.map_summary.text()
    w.map_mode.setCurrentIndex(0)
    w.map_topic.setCurrentIndex(1)
    assert set(w.map.papers) == {"a", "s"} and len(w.map.lines) == 1


def test_papers_that_were_not_placed_can_be_listed(qapp):
    w = research()
    w.show_only.setCurrentIndex(w.show_only.findData("unplaced"))
    assert [p["id"] for p in w.papers_table.papers] == ["m", "l"]


# ----------------------------------------------------------------------------- with the window manager
class Service:
    def __init__(self):
        self.calls, self.fail, self.place = [], False, placement()

    def __call__(self, request):
        path, body = request.url.path.removeprefix("/v1/research/"), json.loads(request.content or b"{}")
        if request.method != "GET":
            self.calls.append((request.method, path, dict(body)))
            if self.fail:
                return httpx.Response(502, json={"error": {"code": "internal_error", "message": "The model is down."}})
        if path.endswith("/compare"):
            self.place = placement(state="found", guess={"areas": [], "kind": "", "idea": "mine", "earlier": [], "skipped": False}, found=FOUND)
        elif path.endswith("/placement") and request.method == "PUT":
            relations = [{"paper_id": "m", "earlier_id": r.get("earlier_id") or "new", "relation": r["relation"], "change": r["change"]} for r in body.pop("relations")]
            self.place = {**self.place, "state": "placed", "final": body, "relations": relations}
        if "/placement" in path:
            return httpx.Response(200, json=self.place)
        return httpx.Response(200, json={"papers": {"papers": PAPERS}, "graph": {"papers": PAPERS, "dependencies": [], "relations": RELATIONS}, "queue": {"items": []},
                                         "collections": {"collections": []}, "areas": {"areas": AREAS}, "progress": progress()}[path])


@pytest.fixture
def placing(tmp_path, pump):
    service = Service()
    wm, _ = make_wm(service, tmp_path)
    wm._reading_clock, wm._paper_files, wm.open_documents = ReadingClock(), {}, {}
    wm.recents, wm._notify_error = SimpleNamespace(add=lambda p: None, link=lambda d, p: None, links=dict, read_to=lambda p: (0, 0)), lambda *a: None
    wm.show_research()
    assert pump(lambda: wm.research_window.papers)
    wm.research_window.place_requested.emit(MAMBA)
    assert pump(lambda: wm.placements and wm.placements.window.isVisible())
    return wm, wm.placements.window, service


def test_from_the_guess_to_the_map(placing, pump):
    wm, w, service = placing
    assert service.calls == []                                          # opening asks for nothing
    w.idea.setPlainText("mine")
    w.compare.click()
    assert pump(lambda: w.placement["found"]) and service.calls[0][1] == "papers/m/placement/compare" and service.calls[0][2]["guess"]["idea"] == "mine"
    assert w.idea.toPlainText() == "mine"
    button(w, "Add to my papers and link").click()
    w.save.click()
    assert pump(lambda: "Saved" in w.status.text())
    method, path, body = service.calls[-1]
    assert (method, path, body["idea"], body["relations"][0]["title"]) == ("PUT", "papers/m/placement", "mine", "Hungry Hippos")
    assert w.may_leave() and len(service.calls) == 2


def test_a_failure_leaves_what_was_written(placing, pump):
    wm, w, service = placing
    service.fail = True
    w.idea.setPlainText("precious")
    w.compare.click()
    assert pump(lambda: "still here" in w.status.text()) and w.compare.isEnabled() and w.idea.toPlainText() == "precious"
    w.save.click()
    assert pump(lambda: "Not saved" in w.status.text()) and w.save.isEnabled() and w.idea.toPlainText() == "precious"


def test_one_step_stands_out_at_a_time(qapp):
    def filled(w):
        return [b.text() for b in w.findChildren(QPushButton) if b.isVisibleTo(w) and b.property("flat") is False]
    assert filled(window(qapp)) == ["Compare with the paper (1 request)"]
    w = window(qapp, placement(state="found", found=FOUND))
    assert filled(w) == ["Save"] and w.title.text() == "Place “Mamba”"
