"""From the paper to a model in Modelwright (D09): what the paper describes, the models built from it, and comparisons.

A plain widget: it shows what it is given and says what the reader asked for through signals. ``WindowManager`` makes
the service calls. Every fact of the spec says where it comes from: a page of the paper (a link to the passage), "not
found in the paper" (the model's reading could not be checked) or "yours" (the reader set it).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox,
                               QVBoxLayout, QWidget)

from ...styles.icons import icon
from ...utils.layouts import clear_layout
from ..common.buttons import plain

_PARTS = (("inputs", "Inputs"), ("outputs", "Outputs"), ("blocks", "Architecture"), ("training", "Training"),
          ("datasets", "Data"), ("results", "Reported results"))
_EDITABLE = ("training", "datasets")          # plain name = value facts; blocks are changed in Modelwright's Studio


def _label(text: str, muted: bool = False, bold: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if muted:
        label.setProperty("muted", True)
    if bold:
        label.setStyleSheet("font-weight: bold;")
    return label


def _heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font-weight: bold; font-size: 11pt; margin-top: 8px;")
    return label


def _card(kind: str = "") -> tuple:
    card = QFrame()
    card.setObjectName("noteCard")
    if kind:
        card.setProperty("kind", kind)
    box = QVBoxLayout(card)
    box.setContentsMargins(8, 6, 8, 6)
    return card, box


def _clear(layout) -> None:
    """``clear_layout``, also inside the rows (nested layouts), whose widgets would otherwise stay on the panel."""
    for i in reversed(range(layout.count())):
        inner = layout.itemAt(i).layout()
        if inner is not None:
            _clear(inner)
    clear_layout(layout)


def _what(part: str, item: Dict[str, Any]) -> str:
    """One fact in words."""
    if part == "blocks":
        name = item.get("name") or item.get("kind") or item.get("id", "")
        times = f" x{item['repeat']}" if (item.get("repeat") or 1) > 1 else ""
        params = ", ".join(f"{k}={v}" for k, v in (item.get("params") or {}).items())
        return f"{name}{times}" + (f" ({params})" if params else "") + (f": {item['description']}" if item.get("description") else "")
    if part in ("inputs", "outputs"):
        extra = ", ".join(x for x in (item.get("shape", ""), item.get("dtype", "")) if x)
        return f"{item.get('name', '')}" + (f" [{extra}]" if extra else "") + (f": {item['description']}" if item.get("description") else "")
    if part == "results":
        on = " on ".join(x for x in (item.get("model", ""), item.get("dataset", "")) if x)
        return f"{item.get('metric', '')} = {item.get('value', '')}" + (f" ({on})" if on else "")
    return f"{item.get('name', '')}: {item.get('value', '')}"


def mean_and_interval(values: List[float]) -> tuple:
    """Mean and the half-width of a 95 % interval (Student's t), for a result Modelwright gives only as runs."""
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    mean = sum(values) / n
    if n == 1:
        return mean, math.nan
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n, 1.96 + 2.4 / (n - 1))
    return mean, t * sd / math.sqrt(n)


def result_lines(result: Dict[str, Any], names: Dict[str, str]) -> List[str]:
    """Modelwright's experiment result in words: each arm's mean with its interval, and the difference to the first arm.

    Reads the shape planned for Modelwright's F2 (``arms: [{model_id|graph_id, metric, mean, ci_low, ci_high, runs}]``,
    ``comparisons: [{arm, difference, ci_low, ci_high, p_value}]``) and falls back to raw runs when the summary is missing."""
    lines = []
    for arm in result.get("arms") or []:
        who = names.get(str(arm.get("model_id") or arm.get("graph_id") or ""), arm.get("name") or arm.get("model_id") or "model")
        metric = arm.get("metric", "")
        mean, low, high = arm.get("mean"), arm.get("ci_low"), arm.get("ci_high")
        runs = [r.get("value") for r in arm.get("runs") or [] if isinstance(r.get("value"), (int, float))]
        if mean is None and runs:
            mean, half = mean_and_interval(runs)
            low, high = (None, None) if math.isnan(half) else (mean - half, mean + half)
        if mean is None:
            lines.append(f"{who}: {arm.get('status', 'no result yet')}")
            continue
        interval = f" (95 % interval {low:.4g} to {high:.4g})" if low is not None and high is not None else ""
        lines.append(f"{who}: {metric} {mean:.4g}{interval}, {len(runs) or arm.get('n', '?')} runs")
    for c in result.get("comparisons") or []:
        who = names.get(str(c.get("model_id") or c.get("arm") or ""), c.get("arm", "a model"))
        if c.get("difference") is None:
            continue
        p = f", p = {c['p_value']:.3g}" if isinstance(c.get("p_value"), (int, float)) else ""
        ci = (f" (95 % interval {c['ci_low']:.3g} to {c['ci_high']:.3g})" if isinstance(c.get("ci_low"), (int, float))
              and isinstance(c.get("ci_high"), (int, float)) else "")
        lines.append(f"{who} minus the paper's model: {c['difference']:+.4g}{ci}{p}")
    return lines


class LabPanel(QWidget):
    refresh_requested = Signal()
    read_requested = Signal()                    # read the paper into a spec (a model call)
    spec_saved = Signal(dict)                    # the spec with the reader's changes
    build_requested = Signal(str, str, str)      # role, idea, based on (model id)
    studio_requested = Signal(str)               # url of a graph in Modelwright's Studio
    remove_requested = Signal(str)               # model id
    experiment_requested = Signal(dict)          # model_ids, dataset, metric, seeds, data_seed
    experiment_opened = Signal(str)              # experiment id
    source_requested = Signal(dict)              # {page, passage, section}: show it in the document
    project_chosen = Signal(str)                 # the Modelwright project of this paper's new models (D09 §5a)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.doc_id = ""
        self._spec: Optional[Dict[str, Any]] = None
        self._status: Dict[str, Any] = {}
        self._models: List[Dict[str, Any]] = []
        self._experiments: List[Dict[str, Any]] = []
        self._detail: Optional[Dict[str, Any]] = None
        self._edits: Dict[tuple, QLineEdit] = {}
        self._chosen: Dict[str, QCheckBox] = {}
        self._busy = False
        self._default_metric = ""
        self._projects: List[Dict[str, Any]] = []        # what the token can open, with its role in each
        self._project: Dict[str, Any] = {}               # the paper's: {project, chosen}

        root = QVBoxLayout(self)
        head = QHBoxLayout()
        title = QLabel("Paper to model")
        title.setStyleSheet("font-weight: bold; font-size: 12pt;")
        self.refresh_button = QPushButton("Refresh")
        plain(self.refresh_button)
        self.refresh_button.setToolTip("Ask Modelwright again and reload")
        self.refresh_button.clicked.connect(self.refresh_requested.emit)
        head.addWidget(title)
        head.addStretch()
        head.addWidget(self.refresh_button)
        root.addLayout(head)
        self.status_label = _label("", muted=True)
        root.addWidget(self.status_label)
        row = QHBoxLayout()
        self.project_label = _label("Project:", muted=True)
        self.project_box = QComboBox()
        self.project_box.setToolTip("Where this paper's new models go in Modelwright. Models built before stay in their project.")
        self.project_box.activated.connect(self._project_picked)
        row.addWidget(self.project_label)
        row.addWidget(self.project_box, 1)
        root.addLayout(row)
        self.busy_label = _label("")
        self.busy_label.hide()
        root.addWidget(self.busy_label)
        self.error_label = _label("")
        self.error_label.setObjectName("panelError")
        self.error_label.hide()
        root.addWidget(self.error_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        self.body = QVBoxLayout(body)
        self.body.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # Made once and moved into the body on each render: they keep what the reader typed.
        self.read_button = QPushButton(icon("summary"), "Read the paper")
        self.read_button.setToolTip("The model reads the paper into a description of its architecture, training and results. Every fact\n"
                                    "is checked against the paper's text.")
        self.read_button.clicked.connect(self.read_requested.emit)
        self.save_button = QPushButton(icon("check"), "Save my changes")
        plain(self.save_button)
        self.save_button.clicked.connect(self._save)
        self.build_button = QPushButton(icon("add"), "Create the paper's model in Modelwright")
        self.build_button.clicked.connect(lambda: self.build_requested.emit("baseline", "", ""))
        self.idea_edit = QLineEdit()
        self.idea_edit.setPlaceholderText("My idea, e.g. use GELU instead of ReLU and halve the hidden size")
        self.idea_edit.textChanged.connect(lambda _t: self._enable())
        self.idea_button = QPushButton(icon("add"), "Add my idea")
        plain(self.idea_button)
        self.idea_button.setToolTip("A copy of the paper's model, changed by your idea, to compare with it")
        self.idea_button.clicked.connect(self._idea)
        self.dataset_edit = QLineEdit()
        self.dataset_edit.setPlaceholderText("Dataset in Modelwright (its id or name)")
        self.dataset_edit.textChanged.connect(lambda _t: self._enable())
        self.metric_edit = QLineEdit()
        self.metric_edit.setPlaceholderText("Metric, e.g. accuracy")
        self.metric_edit.textChanged.connect(lambda _t: self._enable())
        self.seeds_spin = QSpinBox()
        self.seeds_spin.setRange(1, 20)
        self.seeds_spin.setToolTip("How many times each model is trained, each time from another seed.\n"
                                   "With one run a difference may be luck.")
        self.data_seed_spin = QSpinBox()
        self.data_seed_spin.setRange(0, 2 ** 31 - 1)
        self.data_seed_spin.setToolTip("The seed of the validation split: the same for every model, so they are scored on the same data")
        self.compare_button = QPushButton(icon("chart"), "Compare")
        self.compare_button.clicked.connect(self._compare)
        self._render()

    # ------------------------------------------------------------------ what the window manager gives
    def set_defaults(self, seeds: int, data_seed: int, metric: str) -> None:
        """From the ``lab`` settings."""
        self.seeds_spin.setValue(seeds)
        self.data_seed_spin.setValue(data_seed)
        self._default_metric = metric

    def set_document(self, doc_id: str) -> None:
        if doc_id != self.doc_id:
            self.doc_id = str(doc_id)
            self._spec, self._models, self._experiments, self._detail = None, [], [], None
            self._project = {}
            self.idea_edit.clear()
            self.show_error("")
            self._render()

    def clear(self) -> None:
        self.doc_id = ""
        self._spec, self._models, self._experiments, self._detail = None, [], [], None
        self._render()

    def set_status(self, status: Dict[str, Any]) -> None:
        self._status = dict(status or {})
        self._render()

    def set_projects(self, projects: List[Dict[str, Any]]) -> None:
        """Empty when Modelwright could not list them (an older one, or the token was refused)."""
        self._projects = list(projects or [])
        self._render()

    def set_data(self, spec: Optional[Dict[str, Any]], models: List[Dict[str, Any]], experiments: List[Dict[str, Any]],
                 project: Optional[Dict[str, Any]] = None) -> None:
        self._spec, self._models, self._experiments = spec, list(models or []), list(experiments or [])
        if project is not None:
            self._project = dict(project)
        known = {e["id"] for e in self._experiments}
        if self._detail and self._detail["experiment"]["id"] not in known:
            self._detail = None
        self._render()

    def set_spec(self, spec: Dict[str, Any]) -> None:
        self._spec = spec
        self._render()

    def set_detail(self, detail: Dict[str, Any]) -> None:
        self._detail = detail
        self._render()

    def set_busy(self, text: str) -> None:
        """A request is under way (``text`` says which); empty = done. Nothing else can be started meanwhile."""
        self._busy = bool(text)
        self.busy_label.setText(text)
        self.busy_label.setVisible(bool(text))
        self._enable()

    def show_error(self, text: str) -> None:
        self.error_label.setText(text)
        self.error_label.setVisible(bool(text))

    # ------------------------------------------------------------------ what Modelwright allows
    def _paper_project(self) -> Optional[Dict[str, Any]]:
        """The paper's project as Modelwright listed it, None when unknown."""
        current = self._project.get("project")
        return next((p for p in self._projects if p.get("id") == current), None)

    def _project_name(self, project_id: str) -> str:
        return next((p.get("name") or project_id for p in self._projects if p.get("id") == project_id), project_id)

    def _can(self, what: str) -> bool:
        status = self._status
        if not status.get("reachable"):
            return False
        listed = self._paper_project()
        if listed is not None:                               # the role in the paper's own project, not in the setting's
            return bool(listed.get("can_build" if what == "build" else "can_train"))
        auth = status.get("auth")
        if not auth:                                         # an older Modelwright that does not say: let it answer itself
            return True
        return bool(auth.get("ok") and auth.get("can_build" if what == "build" else "can_train"))

    def _status_text(self) -> str:
        status = self._status
        if not status:
            return "Asking Modelwright..."
        listed = self._paper_project()
        if listed is not None and status.get("reachable"):
            if listed.get("can_build") and listed.get("can_train"):
                return "Modelwright is ready."
            return (f"In project '{listed.get('name')}' your role is {listed.get('role') or 'none'}; building and training models need "
                    "developer or above. Choose another project, or ask an admin of this one.")
        auth = status.get("auth") or {}
        who = ""
        if auth.get("ok") and auth.get("enabled"):
            who = f" Signed in to project '{auth.get('project')}' as {auth.get('role') or 'no role'}."
        return (status.get("message") or ("Modelwright is ready." if status.get("reachable") else "Modelwright does not answer.")) + who

    def _enable(self) -> None:
        idle = not self._busy and bool(self.doc_id)
        has_spec = self._spec is not None
        baseline = self._baseline()
        self.read_button.setEnabled(idle)
        self.save_button.setEnabled(idle and has_spec and self._changed())
        self.build_button.setEnabled(idle and has_spec and self._can("build"))
        self.idea_button.setEnabled(idle and baseline is not None and bool(self.idea_edit.text().strip()) and self._can("build"))
        self.compare_button.setEnabled(idle and len(self._picked()) >= 2 and bool(self.dataset_edit.text().strip())
                                       and bool(self.metric_edit.text().strip()) and self._can("train"))
        self.refresh_button.setEnabled(not self._busy)

    # ------------------------------------------------------------------ drawing
    def _render(self) -> None:
        kept = (self.read_button, self.save_button, self.build_button, self.idea_edit, self.idea_button, self.dataset_edit,
                self.metric_edit, self.seeds_spin, self.data_seed_spin, self.compare_button)
        for w in kept:
            w.setParent(None)                            # kept: clear_layout deletes what is still in the layout
        _clear(self.body)
        self._edits, self._chosen = {}, {}
        self.status_label.setText(self._status_text())
        self._render_project()
        if not self.doc_id:
            self.body.addWidget(_label("Open a paper to build the model it describes.", muted=True))
            self._enable()
            return
        self._render_spec()
        self._render_models()
        self._render_compare()
        self.body.addStretch()
        for w in kept:
            if w.parent() is not None:
                w.show()                                 # a new parent leaves a widget hidden
        self._enable()

    def _render_project(self) -> None:
        box, current = self.project_box, self._project.get("project", "")
        box.blockSignals(True)
        box.clear()
        items = list(self._projects)
        if current and current not in {p.get("id") for p in items}:
            items.insert(0, {"id": current, "name": current, "role": "", "can_build": True})      # not listed: still where models go
        for p in items:
            role = f" ({p['role']})" if p.get("role") else ""
            box.addItem(f"{p.get('name') or p['id']}{role}", p["id"])
            if not p.get("can_build", True):
                box.model().item(box.count() - 1).setEnabled(False)
                box.setItemData(box.count() - 1, "You may only look at this project: building needs developer or above",
                                Qt.ItemDataRole.ToolTipRole)
        box.setCurrentIndex(box.findData(current))
        box.blockSignals(False)
        shown = bool(self.doc_id and current)
        self.project_label.setVisible(shown)
        box.setVisible(shown)

    def _project_picked(self, index: int) -> None:
        chosen = self.project_box.itemData(index)
        if chosen and chosen != self._project.get("project"):
            self.project_chosen.emit(chosen)
        self._render_project()                           # shows the paper's project until the service has taken the new one

    def _source_widget(self, source: Dict[str, Any], heading: str = "") -> QWidget:
        if source.get("by_reader"):
            return _label("yours", muted=True)
        if not source.get("stated"):
            label = _label("not found in the paper", muted=True)
            label.setToolTip("The model's reading of this could not be found in the paper's text: check it."
                             + (f'\nIt quoted: "{source.get("quote")}"' if source.get("quote") else ""))
            return label
        page = source.get("page")
        button = QPushButton(f"page {page}" if page else "in the paper")
        button.setProperty("flat", True)
        button.setToolTip(f'"{source.get("quote", "")}"')
        button.clicked.connect(lambda _c=False, s=dict(source): self.source_requested.emit(
            {"page": s.get("page"), "passage": s.get("quote", ""), "sentence": s.get("quote", ""), "section": heading}))
        return button

    def _render_spec(self) -> None:
        self.body.addWidget(_heading("What the paper describes"))
        spec = self._spec
        if spec is None:
            self.body.addWidget(_label("Not read yet. Reading takes one model call; long papers are read up to their references.", muted=True))
            self.body.addWidget(self.read_button)
            self.read_button.setText("Read the paper")
            return
        if spec.get("title"):
            self.body.addWidget(_label(spec["title"], bold=True))
        task = spec.get("task") or {}
        self.body.addWidget(_label(f"{task.get('modality', '')} model, {task.get('kind', '').replace('_', ' ')}", muted=True))
        if spec.get("summary"):
            self.body.addWidget(_label(spec["summary"]))
        unchecked = 0
        for part, title in _PARTS:
            items = spec.get(part) or []
            if not items:
                continue
            self.body.addWidget(_label(title, bold=True))
            grid = QGridLayout()
            grid.setColumnStretch(0, 1)
            for row, item in enumerate(items):
                source = item.get("source") or {}
                unchecked += not (source.get("stated") or source.get("by_reader"))
                if part in _EDITABLE:
                    line = QWidget()
                    box = QHBoxLayout(line)
                    box.setContentsMargins(0, 0, 0, 0)
                    box.addWidget(QLabel(f"{item.get('name', '')}:"))
                    edit = QLineEdit(str(item.get("value", "")))
                    edit.textChanged.connect(lambda _t: self._enable())
                    self._edits[(part, row)] = edit
                    box.addWidget(edit, 1)
                    grid.addWidget(line, row, 0)
                else:
                    grid.addWidget(_label(_what(part, item)), row, 0)
                grid.addWidget(self._source_widget(source, title), row, 1, Qt.AlignmentFlag.AlignTop)
            holder = QWidget()
            holder.setLayout(grid)
            self.body.addWidget(holder)
        questions = list(spec.get("open_questions") or [])
        if questions or unchecked:
            card, box = _card()
            box.addWidget(_label("Open questions", bold=True))
            for q in questions:
                box.addWidget(_label(f"- {q}"))
            box.addWidget(_label("Fill in what the paper leaves out above (training and data), or in Modelwright's Studio once the "
                                 "model is built. What you change is marked as yours, never as the paper's.", muted=True))
            self.body.addWidget(card)
        row = QHBoxLayout()
        row.addWidget(self.save_button)
        self.read_button.setText("Read again")
        row.addWidget(self.read_button)
        row.addStretch()
        self.body.addLayout(row)

    def _render_models(self) -> None:
        self.body.addWidget(_heading("Models"))
        if self._spec is None:
            self.body.addWidget(_label("Read the paper first.", muted=True))
            return
        if not self._models:
            self.body.addWidget(_label("None yet. The model is drafted from the description above, checked by Modelwright and "
                                       "repaired until it is valid; every node says which part of the paper it comes from.", muted=True))
        for model in self._models:
            self.body.addWidget(self._model_card(model))
        if self._baseline() is None:
            self.body.addWidget(self.build_button)
        else:
            self.body.addWidget(_label("Your idea for an improvement, applied to the paper's model:", muted=True))
            self.body.addWidget(self.idea_edit)
            row = QHBoxLayout()
            row.addWidget(self.idea_button)
            row.addStretch()
            self.body.addLayout(row)

    def _model_card(self, model: Dict[str, Any]) -> QFrame:
        card, box = _card("summary" if model.get("valid") else "")
        top = QHBoxLayout()
        pick = QCheckBox()
        pick.setToolTip("Compare this model")
        pick.setChecked(True)
        pick.toggled.connect(lambda _on: self._enable())
        self._chosen[model["id"]] = pick
        top.addWidget(pick)
        role = "the paper's model" if model.get("role") == "baseline" else "your idea"
        top.addWidget(_label(f"{model.get('name', '')} ({role})", bold=True), 1)
        if model.get("open_url"):
            studio = QPushButton(icon("external"), "Open in Studio")
            studio.setProperty("flat", True)
            studio.clicked.connect(lambda _c=False, url=model["open_url"]: self.studio_requested.emit(url))
            top.addWidget(studio)
        remove = QPushButton(icon("delete"), "")
        remove.setProperty("flat", True)
        remove.setToolTip("Forget this model here (its graph stays in Modelwright)")
        remove.clicked.connect(lambda _c=False, i=model["id"]: self.remove_requested.emit(i))
        top.addWidget(remove)
        box.addLayout(top)
        if model.get("idea"):
            box.addWidget(_label(f"Idea: {model['idea']}", muted=True))
        if model.get("project") and self._project.get("project") and model["project"] != self._project["project"]:
            box.addWidget(_label(f"In Modelwright project {self._project_name(model['project'])}", muted=True))
        if model.get("valid"):
            box.addWidget(_label("Valid in Modelwright.", muted=True))
        else:
            box.addWidget(_label("Still has problems; fix them in the Studio:"))
            for p in model.get("problems") or []:
                box.addWidget(_label(f"- {p}", muted=True))
        for c in (model.get("changes") or [])[:8]:
            box.addWidget(_label(f"- {c}", muted=True))
        return card

    def _render_compare(self) -> None:
        self.body.addWidget(_heading("Compare"))
        if len(self._models) < 2:
            self.body.addWidget(_label("Build the paper's model and at least one idea to compare them.", muted=True))
        else:
            form = QGridLayout()
            form.addWidget(QLabel("Dataset"), 0, 0)
            form.addWidget(self.dataset_edit, 0, 1, 1, 3)
            form.addWidget(QLabel("Metric"), 1, 0)
            form.addWidget(self.metric_edit, 1, 1, 1, 3)
            form.addWidget(QLabel("Runs each"), 2, 0)
            form.addWidget(self.seeds_spin, 2, 1)
            form.addWidget(QLabel("Data seed"), 2, 2)
            form.addWidget(self.data_seed_spin, 2, 3)
            holder = QWidget()
            holder.setLayout(form)
            self.body.addWidget(holder)
            if not self.metric_edit.text().strip():
                self.metric_edit.setText(self._paper_metric() or self._default_metric)
            row = QHBoxLayout()
            row.addWidget(self.compare_button)
            row.addStretch()
            self.body.addLayout(row)
            if self._status.get("reachable") and not self._can("train"):
                self.body.addWidget(_label("Your Modelwright token may not train models; see above.", muted=True))
        for exp in self._experiments:
            row = QHBoxLayout()
            row.addWidget(_label(f"{exp.get('name') or 'Comparison'}: {exp.get('status') or 'started'}"), 1)
            show = QPushButton("Show")
            show.setProperty("flat", True)
            show.clicked.connect(lambda _c=False, i=exp["id"]: self.experiment_opened.emit(i))
            row.addWidget(show)
            self.body.addLayout(row)
        if self._detail:
            self.body.addWidget(self._detail_card(self._detail))

    def _detail_card(self, detail: Dict[str, Any]) -> QFrame:
        card, box = _card("summary")
        exp = detail.get("experiment") or {}
        box.addWidget(_label(f"{exp.get('name') or 'Comparison'}: {exp.get('status') or ''}", bold=True))
        names = {m["id"]: m.get("name", "") for m in self._models}
        names.update({m.get("graph_id", ""): m.get("name", "") for m in self._models})
        lines = result_lines(detail.get("result") or {}, names)
        for line in lines or ["No result yet. Modelwright is still training; press Show again later."]:
            box.addWidget(_label(line))
        reported = detail.get("reported") or []
        if reported:
            box.addWidget(_label("The paper reports:", bold=True))
            for r in reported:
                line = QHBoxLayout()
                line.addWidget(_label(_what("results", r), muted=True), 1)
                line.addWidget(self._source_widget(r.get("source") or {}, "Reported results"))
                box.addLayout(line)
            box.addWidget(_label("A small model on your data will rarely match the paper's numbers; compare the models with each other.",
                                 muted=True))
        return card

    # ------------------------------------------------------------------ what the reader does
    def _baseline(self) -> Optional[Dict[str, Any]]:
        return next((m for m in self._models if m.get("role") == "baseline"), None)

    def _picked(self) -> List[str]:
        return [i for i, box in self._chosen.items() if box.isChecked()]

    def _paper_metric(self) -> str:
        results = (self._spec or {}).get("results") or []
        return results[0].get("metric", "") if results else ""

    def _changed(self) -> bool:
        spec = self._spec or {}
        return any(edit.text() != str(spec[part][row].get("value", "")) for (part, row), edit in self._edits.items())

    def edited_spec(self) -> Dict[str, Any]:
        """The spec with what the reader typed. The service marks a changed fact as the reader's."""
        spec = {k: (list(v) if isinstance(v, list) else v) for k, v in (self._spec or {}).items()}
        for (part, row), edit in self._edits.items():
            items = spec[part] = [dict(x) for x in spec[part]]
            items[row]["value"] = edit.text().strip()
        return spec

    def _save(self) -> None:
        if self._changed():
            self.spec_saved.emit(self.edited_spec())

    def _idea(self) -> None:
        baseline, idea = self._baseline(), self.idea_edit.text().strip()
        if baseline is not None and idea:
            self.build_requested.emit("variant", idea, baseline["id"])

    def idea_built(self) -> None:
        self.idea_edit.clear()

    def _compare(self) -> None:
        seeds = self.seeds_spin.value()
        self.experiment_requested.emit({"model_ids": self._ordered(self._picked()), "dataset": self.dataset_edit.text().strip(),
                                        "metric": self.metric_edit.text().strip(), "seeds": list(range(1, seeds + 1)),
                                        "data_seed": self.data_seed_spin.value()})

    def _ordered(self, ids: List[str]) -> List[str]:
        """The paper's model first: every other arm is compared with it."""
        baseline = self._baseline()
        return sorted(ids, key=lambda i: 0 if baseline and i == baseline["id"] else 1)
