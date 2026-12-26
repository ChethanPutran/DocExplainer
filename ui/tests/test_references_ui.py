"""Importing and exporting BibTeX in the Research window (docs/design/d16-literature-review.md, section 5)."""
import json

import httpx
import pytest
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog

from doc_explainer_ui.gui.windows.research_window import ReferencesDialog
from test_research_ui import Service, collection, heard, paper, shown
from test_service_actions import make_wm


def entry(state="new", title="Adam", **more):
    return {"line": 3, "state": state, "key": "k", "title": title, "authors": "Diederik Kingma", "year": 2014, "paper_id": "", "filled": [], "problem": "", **more}


class Bib(Service):
    def __init__(self):
        super().__init__()
        self.imports, self.found, self.out = [], [entry()], {"filename": "x.bib", "text": "@misc{é}\n", "count": 1, "incomplete": []}

    def __call__(self, req):
        if req.url.path.endswith("/references/import"):
            self.imports.append(json.loads(req.content))
            return httpx.Response(200, json={"entries": self.found, "saved": not self.imports[-1].get("dry_run", True)})
        if req.url.path.endswith("/references/export"):
            self.imports.append(dict(req.url.params))
            return httpx.Response(200, json=self.out)
        return super().__call__(req)


@pytest.fixture
def desk(tmp_path, pump):
    service = Bib()
    wm, _ = make_wm(service, tmp_path)
    wm.show_research()
    pump(lambda: wm.research_window.papers)
    yield wm, service, tmp_path
    wm.research_window.close()


def test_the_list_says_what_will_happen(qapp):
    dialog = ReferencesDialog([entry(), entry("known", "Old"), entry("unreadable", "", problem="a closing brace is missing")], [collection("c", "Models", [])])
    assert [dialog.list.item(i).text() for i in range(3)] == ["Adam\nDiederik Kingma, 2014", "Old\nDiederik Kingma, 2014", "Line 3 (k): a closing brace is missing"]
    assert dialog.into.count() == 2 and dialog.buttons.button(QDialogButtonBox.StandardButton.Save).isEnabled()
    nothing = ReferencesDialog([entry("unreadable")], [])
    assert not nothing.buttons.button(QDialogButtonBox.StandardButton.Save).isEnabled()


def test_a_file_is_looked_at_first_and_saved_after_a_yes(desk, pump, monkeypatch):
    wm, service, tmp = desk
    file = tmp / "a.bib"
    file.write_bytes("@misc{k, title={Größe}}".encode("latin-1"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(file), ""))
    answers = [QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted]
    monkeypatch.setattr(ReferencesDialog, "exec", lambda self: answers.pop(0))
    wm.research_window.import_action.trigger()
    assert pump(lambda: len(answers) == 1) and [i["dry_run"] for i in service.imports] == [True] and "Größe" in service.imports[0]["text"]
    wm.research_window.import_action.trigger()
    assert pump(lambda: "1 new paper." in wm.research_window.status.text())
    assert [i["dry_run"] for i in service.imports] == [True, True, False] and "collection_id" not in service.imports[-1]


def test_an_empty_or_huge_file_says_so(desk, pump):
    wm, service, tmp = desk
    (tmp / "empty.bib").write_text(" ")
    wm.import_references(str(tmp / "empty.bib"))
    assert pump(lambda: "empty" in wm.research_window.status.text())
    (tmp / "big.bib").write_bytes(b" " * 5_000_001)
    wm.import_references(str(tmp / "big.bib"))
    assert pump(lambda: "5 MB" in wm.research_window.status.text()) and service.imports == []


def test_export_writes_the_file_and_names_what_is_missing(desk, pump):
    wm, service, tmp = desk
    service.out["incomplete"] = [{"paper_id": "p", "key": f"k{i}", "missing": ["journal"]} for i in range(4)]
    wm.export_references("c", str(tmp / "o.bib"))
    assert pump(lambda: "Saved 1 reference in o.bib." in wm.research_window.status.text())
    assert "missing in 4: k0 (journal), k1 (journal), k2 (journal) and 1 more" in wm.research_window.status.text()
    assert (tmp / "o.bib").read_text(encoding="utf-8") == "@misc{é}\n" and service.imports == [{"collection_id": "c"}]


def test_the_collection_in_front_is_exported_else_everything(qapp, monkeypatch):
    window = shown([paper("a", "A")], (), [collection("c", "Big: models", ["a"])])
    asked, names = heard(window.export_requested), []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda parent, title, name, kinds: (names.append(name), ("/x/file", ""))[1])
    window.export_button.click()
    window.tabs.setCurrentIndex(2)
    window.export_button.click()
    assert asked == [("", "/x/file.bib"), ("c", "/x/file.bib")] and names == ["references.bib", "Big models.bib"]
    assert not shown((), ()).export_button.isEnabled()
