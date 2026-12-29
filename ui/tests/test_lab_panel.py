"""The Paper to model tab (D09): what the paper says with its sources, the models built from it, and fair comparisons."""
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QLabel, QLineEdit, QPushButton

from doc_explainer_sdk import DocExplainerError, NotFoundError
from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.utils.background import Background
from doc_explainer_ui.gui.widgets.sidebar.lab_panel import LabPanel, mean_and_interval, result_lines
from doc_explainer_ui.gui.widgets.sidebar.sidebar import Sidebar


def source(page=None, quote="", stated=False, by_reader=False):
    return {"page": page, "quote": quote, "stated": stated, "by_reader": by_reader}


SPEC = {
    "title": "A small residual network", "summary": "Stacks of residual blocks.", "task": {"modality": "vision", "kind": "classification"},
    "inputs": [{"name": "image", "shape": "3x32x32", "dtype": "float32", "description": "", "source": source(2, "32x32 images", True)}],
    "outputs": [], "datasets": [],
    "blocks": [{"id": "b1", "name": "Residual block", "kind": "residual", "repeat": 3, "after": [], "params": {"channels": 64},
                "description": "", "source": source(3, "three residual blocks of 64 channels", True)}],
    "training": [{"name": "optimizer", "value": "SGD", "source": source(4, "trained with SGD", True)},
                 {"name": "learning rate", "value": "0.1", "source": source(None, "lr 0.1", False)}],
    "results": [{"metric": "accuracy", "value": "93.0", "dataset": "CIFAR-10", "model": "", "source": source(6, "93.0% on CIFAR-10", True)}],
    "open_questions": ["The weight decay is not given."],
}
READY = {"reachable": True, "message": "Modelwright is ready.", "auth": {"ok": True, "enabled": True, "project": "papers",
                                                                         "role": "developer", "can_build": True, "can_train": True}}


def model(i, role="baseline", valid=True, idea=""):
    return {"id": i, "doc_id": "d1", "graph_id": f"g-{i}", "name": f"Model {i}", "role": role, "idea": idea, "based_on": "",
            "valid": valid, "problems": [] if valid else ["E-SHAPE: shapes do not match"], "changes": [], "created_at": 1.0,
            "open_url": f"http://127.0.0.1:3000/studio/models/g-{i}"}


def texts(panel):
    QCoreApplication.processEvents()
    return " | ".join(w.text() for w in panel.findChildren(QLabel) if w.isVisibleTo(panel))


def button(panel, text):
    QCoreApplication.processEvents()
    found = [b for b in panel.findChildren(QPushButton) if b.text() == text and b.isVisibleTo(panel)]
    assert found, f"no button {text!r}"
    return found[0]


@pytest.fixture
def panel(qapp):
    p = LabPanel()
    p.set_defaults(3, 0, "accuracy")
    p.resize(500, 900)
    p.show()
    p.set_document("d1")
    yield p
    p.close()


def test_before_the_paper_is_read_only_reading_is_offered(panel):
    panel.set_status(READY)
    panel.set_data(None, [], [])
    assert panel.read_button.isVisibleTo(panel) and panel.read_button.isEnabled() and panel.read_button.text() == "Read the paper"
    assert not panel.build_button.isVisibleTo(panel)
    assert "Signed in to project 'papers' as developer" in panel.status_label.text()


def test_each_fact_says_where_it_comes_from_and_a_page_shows_the_passage(panel):
    panel.set_status(READY)
    panel.set_data(SPEC, [], [])
    shown = texts(panel)
    assert "Residual block x3 (channels=64)" in shown and "not found in the paper" in shown and "The weight decay is not given." in shown
    asked = []
    panel.source_requested.connect(asked.append)
    button(panel, "page 3").click()
    assert asked == [{"page": 3, "passage": "three residual blocks of 64 channels", "sentence": "three residual blocks of 64 channels",
                      "section": "Architecture"}]


def test_what_the_reader_types_is_saved_and_nothing_else_changes(panel):
    panel.set_status(READY)
    panel.set_data(SPEC, [], [])
    assert not panel.save_button.isEnabled()
    saved = []
    panel.spec_saved.connect(saved.append)
    edit = [e for e in panel.findChildren(QLineEdit) if e.text() == "0.1"][0]
    edit.setText("0.05")
    assert panel.save_button.isEnabled()
    panel.save_button.click()
    assert saved[0]["training"][1]["value"] == "0.05" and saved[0]["training"][0] == SPEC["training"][0]
    assert SPEC["training"][1]["value"] == "0.1"                        # the shown spec itself is untouched until the server answers


@pytest.mark.parametrize("auth, allowed", [
    ({"ok": True, "enabled": True, "role": "viewer", "can_build": False, "can_train": False}, False),
    ({"ok": False, "message": "Modelwright did not accept the token"}, False),
    (None, True),                                       # an older Modelwright that does not say what the token may do
])
def test_building_is_offered_only_when_the_modelwright_token_may_build(panel, auth, allowed):
    panel.set_status({"reachable": True, "message": "", "auth": auth})
    panel.set_data(SPEC, [], [])
    assert panel.build_button.isVisibleTo(panel) and panel.build_button.isEnabled() is allowed
    panel.set_status({"reachable": False, "message": "Modelwright does not answer at http://127.0.0.1:8100/api/v1.", "auth": None})
    assert not panel.build_button.isEnabled() and "does not answer" in panel.status_label.text()


PROJECTS = [{"id": "default", "name": "Default", "role": "viewer", "can_build": False, "can_train": False},
            {"id": "p_ssm", "name": "SSM papers", "role": "admin", "can_build": True, "can_train": True}]


def test_the_papers_project_decides_what_may_be_built_and_another_can_be_chosen(panel):
    """D09 §5a: the role that counts is the one in the paper's project; a project the reader may only look at is listed, not chosen."""
    chosen = []
    panel.project_chosen.connect(chosen.append)
    panel.set_status(READY)
    panel.set_projects(PROJECTS)
    panel.set_data(SPEC, [dict(model("m1"), project="p_ssm")], [], {"project": "default", "chosen": False})
    box = panel.project_box
    assert box.isVisibleTo(panel) and [box.itemText(i) for i in range(box.count())] == ["Default (viewer)", "SSM papers (admin)"]
    assert box.currentData() == "default" and not box.model().item(0).isEnabled()
    assert not panel.build_button.isEnabled() and "your role is viewer" in panel.status_label.text()
    assert "In Modelwright project SSM papers" in texts(panel)                    # a model made elsewhere says so

    box.activated.emit(1)
    assert chosen == ["p_ssm"] and box.currentData() == "default"                 # until the service took it
    panel.set_data(SPEC, [dict(model("m1"), project="p_ssm")], [], {"project": "p_ssm", "chosen": True})
    assert box.currentData() == "p_ssm" and panel.build_button.isEnabled() and panel.status_label.text() == "Modelwright is ready."
    assert "In Modelwright project" not in texts(panel)

    panel.set_projects([])                                                        # Modelwright could not list them
    assert [box.itemText(i) for i in range(box.count())] == ["p_ssm"] and panel.build_button.isEnabled()
    panel.set_document("d2")
    assert not box.isVisibleTo(panel)


def test_an_idea_is_built_on_the_papers_model(panel):
    panel.set_status(READY)
    panel.set_data(SPEC, [model("m1", valid=False)], [])
    shown = texts(panel)
    assert "Model m1 (the paper's model)" in shown and "E-SHAPE: shapes do not match" in shown
    assert not panel.build_button.isVisibleTo(panel) and not panel.idea_button.isEnabled()
    built, studio = [], []
    panel.build_requested.connect(lambda *a: built.append(a))
    panel.studio_requested.connect(studio.append)
    panel.idea_edit.setText("GELU instead of ReLU")
    panel.idea_button.click()
    button(panel, "Open in Studio").click()
    assert built == [("variant", "GELU instead of ReLU", "m1")] and studio == ["http://127.0.0.1:3000/studio/models/g-m1"]


def test_a_comparison_needs_two_models_and_a_dataset_and_puts_the_papers_model_first(panel):
    panel.set_status(READY)
    panel.set_data(SPEC, [model("m2", "variant", idea="GELU"), model("m1")], [])
    assert panel.metric_edit.text() == "accuracy" and not panel.compare_button.isEnabled()
    panel.dataset_edit.setText("cifar10-small")
    assert panel.compare_button.isEnabled()
    panel.seeds_spin.setValue(4)
    asked = []
    panel.experiment_requested.connect(asked.append)
    panel.compare_button.click()
    assert asked == [{"model_ids": ["m1", "m2"], "dataset": "cifar10-small", "metric": "accuracy", "seeds": [1, 2, 3, 4], "data_seed": 0}]
    panel._chosen["m2"].setChecked(False)
    assert not panel.compare_button.isEnabled()


def test_a_result_shows_each_model_with_its_interval_next_to_the_papers_numbers(panel):
    panel.set_status(READY)
    models = [model("m1"), model("m2", "variant")]
    exp = {"id": "e1", "doc_id": "d1", "remote_id": "r1", "name": "GELU vs paper", "model_ids": ["m1", "m2"], "created_at": 1.0, "status": "done"}
    panel.set_data(SPEC, models, [exp])
    opened = []
    panel.experiment_opened.connect(opened.append)
    button(panel, "Show").click()
    assert opened == ["e1"]
    result = {"arms": [{"model_id": "m1", "metric": "accuracy", "runs": [{"value": 0.80}, {"value": 0.82}, {"value": 0.84}]},
                       {"graph_id": "g-m2", "metric": "accuracy", "mean": 0.85, "ci_low": 0.84, "ci_high": 0.86, "n": 3}],
              "comparisons": [{"model_id": "m2", "difference": 0.03, "ci_low": 0.01, "ci_high": 0.05, "p_value": 0.02}]}
    panel.set_detail({"experiment": exp, "result": result, "reported": SPEC["results"]})
    shown = texts(panel)
    assert "Model m1: accuracy 0.82 (95 % interval 0.7703 to 0.8697), 3 runs" in shown
    assert "Model m2: accuracy 0.85 (95 % interval 0.84 to 0.86), 3 runs" in shown
    assert "Model m2 minus the paper's model: +0.03 (95 % interval 0.01 to 0.05), p = 0.02" in shown
    assert "accuracy = 93.0 (CIFAR-10)" in shown


def test_the_interval_of_runs_uses_students_t():
    mean, half = mean_and_interval([1.0, 2.0, 3.0])
    assert mean == 2.0 and round(half, 3) == 2.484                    # t(0.975, 2) = 4.303, sd 1, n 3
    assert result_lines({"arms": [{"model_id": "x", "status": "running"}]}, {"x": "Mine"}) == ["Mine: running"]


def test_the_sidebar_has_the_tab_and_clears_it_with_the_document(qapp):
    sidebar = Sidebar()
    assert sidebar.tab_widget.tabText(3) == "Model"
    sidebar.lab_panel.set_document("d1")
    sidebar.clear()
    assert sidebar.lab_panel.doc_id == ""


# ---------------------------------------------------------------------- through the window manager, with a fake service
class FakeClient:
    def __init__(self):
        self.spec, self.models, self.calls, self.fail = None, [], [], None

    def lab_status(self):
        self.calls.append("status")
        return SimpleNamespace(model_dump=lambda mode=None: READY)

    project = "default"

    def lab_projects(self):
        self.calls.append("projects")
        return [SimpleNamespace(model_dump=lambda mode=None, p=p: p) for p in PROJECTS]

    def lab_project(self, d):
        return SimpleNamespace(model_dump=lambda mode=None: {"project": self.project, "chosen": self.project != "default"})

    def set_lab_project(self, d, project):
        self.calls.append(("project", d, project))
        self.project = project

    def get_spec(self, d):
        if self.spec is None:
            raise NotFoundError("No spec yet", code="spec_not_found")
        return SimpleNamespace(model_dump=lambda mode=None: self.spec)

    def lab_models(self, d):
        return [SimpleNamespace(model_dump=lambda mode=None, m=m: m) for m in self.models]

    def lab_experiments(self, d):
        return []

    def extract_spec(self, d):
        self.calls.append("extract")
        if self.fail:
            raise self.fail
        self.spec = SPEC
        return SPEC

    def build_model(self, d, role, idea, based_on):
        self.calls.append(("build", role, idea, based_on))
        self.models.append(model(f"m{len(self.models) + 1}", role, idea=idea or ""))
        return SimpleNamespace(id=self.models[-1]["id"])


@pytest.fixture
def wm(qapp):
    w = object.__new__(WindowManager)
    w.logger, w.config, w._bg = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None), UIConfig(), Background()
    w.client, w._status = FakeClient(), lambda *a: None
    sidebar = Sidebar()
    w.main_window = SimpleNamespace(sidebar=sidebar)
    yield w
    sidebar.close()


def test_the_tab_loads_reads_and_builds_through_the_service(wm, pump):
    panel = wm._lab()
    wm.refresh_lab("d1")
    assert pump(lambda: panel._status == READY and not panel._busy)
    assert panel.seeds_spin.value() == wm.config.lab.seeds and panel._spec is None
    wm.read_paper("d1")
    assert pump(lambda: panel._spec == SPEC and not panel._busy)
    wm.build_lab_model("d1", "baseline")
    assert pump(lambda: len(panel._models) == 1 and not panel._busy)
    panel.idea_edit.setText("wider")
    wm.build_lab_model("d1", "variant", "wider", "m1")
    assert pump(lambda: len(panel._models) == 2 and not panel._busy) and panel.idea_edit.text() == ""
    wm.refresh_lab("d1")
    assert pump(lambda: not panel._busy) and wm.client.calls.count("status") == 1      # Modelwright is asked again only on Refresh


def test_the_tab_lists_the_projects_once_and_a_chosen_one_is_saved_for_the_paper(wm, pump):
    panel = wm._lab()
    wm.refresh_lab("d1")
    assert pump(lambda: panel._projects == PROJECTS and panel._project.get("project") == "default" and not panel._busy)
    wm.choose_lab_project("d1", "p_ssm")
    assert pump(lambda: panel.project_box.currentData() == "p_ssm" and not panel._busy)
    assert ("project", "d1", "p_ssm") in wm.client.calls
    wm.refresh_lab("d1")
    assert pump(lambda: not panel._busy) and wm.client.calls.count("projects") == 1   # listed again only on Refresh


def test_a_failure_is_shown_on_the_tab_and_an_answer_for_another_paper_is_dropped(wm, pump):
    panel = wm._lab()
    wm.client.fail = DocExplainerError("Modelwright does not answer", code="lab_unavailable")
    panel.set_document("d1")
    wm.read_paper("d1")
    assert pump(lambda: panel.error_label.isVisibleTo(panel) or "does not answer" in panel.error_label.text())
    assert "Reading the paper (one model call, up to a few minutes) failed: Modelwright does not answer" == panel.error_label.text()
    assert not panel._busy
    wm.client.fail = None
    wm.read_paper("d1")
    panel.set_document("d2")
    pump(lambda: False, timeout=0.3)
    assert panel._spec is None and panel.doc_id == "d2"
