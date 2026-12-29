"""The lab's operations: read a paper into a spec, build its model in Modelwright, add the reader's ideas, compare them (D09).

Results are plain dictionaries, ready for the API. Nothing is sent to Modelwright unless the reader asks for it.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional

from ..common.ports import JsonLLM
from . import draft, spec as specs
from .models import ROLES, LabError, LabExperiment, LabModel, clean_spec, sourced_parts
from .ports import ModelStudio, PaperText
from .store import SqliteLabStore

_NO_STUDIO = "Modelwright is not set up: give its address in backend_config.yaml (modelwright.url) and start it."


def _content(item: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in item.items() if k != "source"}


class LabService:
    def __init__(self, store: SqliteLabStore, llm: JsonLLM, paper: PaperText, studio: Optional[ModelStudio], *,
                 max_paper_chars: int, repair_rounds: int, clock: Callable[[], float] = time.time):
        self._store, self._llm, self._paper, self._studio = store, llm, paper, studio
        self._limit, self._rounds, self._clock = max_paper_chars, repair_rounds, clock

    def _need_studio(self) -> ModelStudio:
        if self._studio is None:
            raise LabError("lab_unavailable", _NO_STUDIO)
        return self._studio

    # ------------------------------------------------------------------ projects (D09 §5a)
    def _where(self, project: str) -> str:
        """The project a model or experiment is in: rows from before projects were kept were made in ``modelwright.project``."""
        return project or (self._studio.project if self._studio else "")

    def _in(self, project: str) -> ModelStudio:
        return self._need_studio().within(self._where(project))

    def projects(self) -> List[Dict[str, Any]]:
        return self._need_studio().projects()

    def paper_project(self, user_id: str, doc_id: str) -> Dict[str, Any]:
        """Where the paper's new models go: the reader's choice for it, else the project chosen last for any paper, else the setting."""
        chosen = self._store.paper_project(user_id, doc_id)
        if chosen:
            return {"project": chosen, "chosen": True}
        return {"project": self._where(self._store.last_project(user_id) or ""), "chosen": False}

    def set_paper_project(self, user_id: str, doc_id: str, project: str) -> Dict[str, Any]:
        """Asks Modelwright first: the token must be allowed to build there. Models built before stay where they are."""
        project = (project or "").strip()
        if not project:
            raise LabError("invalid_params", "Name the Modelwright project.")
        status = self._need_studio().within(project).status()
        auth = status.get("auth")
        if auth is None and not status.get("reachable"):
            raise LabError("lab_unavailable", status.get("message") or "Modelwright does not answer.")
        if auth is not None and not auth.get("ok"):
            raise LabError("invalid_params", auth.get("message") or f"Modelwright refused project '{project}'.")
        if auth is not None and not auth.get("can_build"):
            raise LabError("invalid_params", f"In Modelwright project '{project}' your role is {auth.get('role') or 'none'}; building "
                                             "models there needs developer or above. Ask an admin of the project, or choose another.")
        self._store.set_paper_project(user_id, doc_id, project, self._clock())
        return self.paper_project(user_id, doc_id)

    def status(self) -> Dict[str, Any]:
        if self._studio is None:
            return {"reachable": False, "url": "", "message": _NO_STUDIO, "capabilities": None, "auth": None}
        return self._studio.status()

    # ------------------------------------------------------------------ the spec
    def extract_spec(self, user_id: str, doc_id: str) -> Dict[str, Any]:
        passages = self._paper.passages(doc_id)
        if not passages:
            raise LabError("processing_failed", "This document has no text to read a model from.")
        answer = self._llm.ask_json(specs.SYSTEM, specs.prompt(passages, self._limit))
        try:
            spec = specs.read(answer, passages)
        except ValueError as e:
            raise LabError("processing_failed", str(e)) from e
        self._store.save_spec(user_id, doc_id, spec, self._clock())
        return spec

    def spec(self, user_id: str, doc_id: str) -> Dict[str, Any]:
        found = self._store.spec(user_id, doc_id)
        if found is None:
            raise LabError("spec_not_found", "No model has been read from this paper yet. Read it first.")
        return found

    def update_spec(self, user_id: str, doc_id: str, given: Dict[str, Any]) -> Dict[str, Any]:
        """The reader's corrections. A part the reader changed or added is theirs (``by_reader``, not stated by the paper); a part
        left as it was keeps its checked source, so a client can never make a fact look "stated"."""
        before = {(section, key): item for section, key, item in sourced_parts(self.spec(user_id, doc_id))}
        new = clean_spec(given)
        for section, key, item in sourced_parts(new):
            old = before.get((section, key))
            if old is not None and _content(old) == _content(item):
                item["source"] = old["source"]
            else:
                item["source"] = {"page": None, "quote": "", "stated": False, "by_reader": True}
        self._store.save_spec(user_id, doc_id, new, self._clock())
        return new

    # ------------------------------------------------------------------ models
    def _out(self, m: LabModel) -> Dict[str, Any]:
        project = self._where(m.project)
        return {**asdict(m), "project": project, "open_url": self._studio.within(project).open_url(m.graph_id) if self._studio else ""}

    def build_model(self, user_id: str, doc_id: str, paper: Dict[str, Any], role: str = "baseline", idea: str = "",
                    based_on: str = "", name: str = "") -> Dict[str, Any]:
        """The paper's model (``baseline``) from the spec, or a ``variant``: the model ``based_on`` changed by ``idea``."""
        if role not in ROLES:
            raise LabError("invalid_params", f"role must be one of {', '.join(ROLES)}.")
        idea = " ".join((idea or "").split())
        self._need_studio()
        spec = self.spec(user_id, doc_id)
        title = spec.get("title") or paper.get("title") or "Paper model"
        stamp = {"source": "doc-explainer", "doc_id": doc_id, "title": paper.get("title") or title,
                 "arxiv_id": paper.get("arxiv_id", ""), "doi": paper.get("doi", ""), "role": role}
        if role == "baseline":
            if idea or based_on:
                raise LabError("invalid_params", "The paper's own model takes no idea; build a variant for that.")
            project = self.paper_project(user_id, doc_id)["project"]
            studio = self._in(project)
            result = draft.draft_baseline(self._llm, studio, spec, stamp, name or title, studio.status(), self._rounds)
        else:
            if not idea:
                raise LabError("invalid_params", "Describe the idea to try.")
            base = self._store.model(user_id, based_on) if based_on else None
            if base is None or base.doc_id != doc_id:
                raise LabError("lab_model_not_found", "Choose which model of this paper the idea changes.")
            project = self._where(base.project)                     # beside its baseline, so that the two can be compared
            studio = self._in(project)
            package = studio.get_graph(base.graph_id).get("package") or {}
            stamp.update(idea=idea, based_on_graph=base.graph_id)
            result = draft.draft_variant(self._llm, studio, spec, package, idea, stamp, name or f"{title} + my idea",
                                         studio.status(), self._rounds)
        try:
            graph = studio.create_graph(result.package)
        except LabError as e:
            raise LabError(e.code, f"Modelwright did not take the graph the model wrote: {e}") from e
        model = LabModel(id=uuid.uuid4().hex[:12], doc_id=doc_id, graph_id=str(graph.get("id", "")), name=result.package["name"],
                         role=role, idea=idea, based_on=based_on if role == "variant" else "", valid=result.valid,
                         problems=result.problems, changes=result.changes + result.notes, created_at=self._clock(), project=project)
        self._store.add_model(user_id, model)
        return self._out(model)

    def models(self, user_id: str, doc_id: str) -> List[Dict[str, Any]]:
        return [self._out(m) for m in self._store.models(user_id, doc_id)]

    def _model(self, user_id: str, doc_id: str, model_id: str) -> LabModel:
        found = self._store.model(user_id, model_id)
        if found is None or found.doc_id != doc_id:
            raise LabError("lab_model_not_found", "That model is not one of this paper's.")
        return found

    def remove_model(self, user_id: str, doc_id: str, model_id: str) -> None:
        """Forgets the link; the graph stays in Modelwright."""
        self._model(user_id, doc_id, model_id)
        self._store.remove_model(user_id, model_id)

    # ------------------------------------------------------------------ experiments
    def start_experiment(self, user_id: str, doc_id: str, model_ids: List[str], dataset: str, seeds: List[int], metric: str,
                         settings: Dict[str, Any], data_seed: int, name: str = "") -> Dict[str, Any]:
        if len(set(model_ids)) != len(model_ids):
            raise LabError("invalid_params", "Each model can be in an experiment once.")
        models = [self._model(user_id, doc_id, i) for i in model_ids]
        models.sort(key=lambda m: m.role != "baseline")           # the paper's model is what the others are compared with
        projects = sorted({self._where(m.project) for m in models})
        if len(projects) > 1:
            raise LabError("invalid_params", f"These models are in different Modelwright projects ({', '.join(projects)}); an experiment "
                                             "compares models of one project.")
        studio = self._in(projects[0])
        name = name or f"{models[0].name} vs {len(models) - 1} idea(s)"
        remote = studio.start_experiment({
            "name": name, "dataset": dataset, "data_seed": data_seed, "seeds": seeds, "base_settings": settings, "metric": metric,
            "arms": [{"label": m.name, "model_graph": m.graph_id, "graph_revision": None, "settings": {}} for m in models]})
        experiment = LabExperiment(id=uuid.uuid4().hex[:12], doc_id=doc_id, remote_id=str(remote.get("id", "")), name=name,
                                   model_ids=[m.id for m in models], created_at=self._clock(), project=projects[0])
        self._store.add_experiment(user_id, experiment)
        return {**asdict(experiment), "status": remote.get("status", "")}

    def experiments(self, user_id: str, doc_id: str) -> List[Dict[str, Any]]:
        return [{**asdict(e), "project": self._where(e.project), "status": ""} for e in self._store.experiments(user_id, doc_id)]

    def experiment(self, user_id: str, doc_id: str, experiment_id: str) -> Dict[str, Any]:
        """Modelwright's result, with the numbers the paper reports beside it."""
        found = self._store.experiment(user_id, experiment_id)
        if found is None or found.doc_id != doc_id:
            raise LabError("lab_experiment_not_found", "That experiment is not one of this paper's.")
        result = self._in(found.project).experiment(found.remote_id)
        spec = self._store.spec(user_id, doc_id) or {}
        return {"experiment": {**asdict(found), "project": self._where(found.project), "status": result.get("status", "")}, "result": result,
                "reported": spec.get("results", [])}

    # ------------------------------------------------------------------ documents
    def forget_document(self, doc_id: str) -> None:
        self._store.forget_document(doc_id)
