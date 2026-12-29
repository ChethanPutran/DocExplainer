"""The lab side of the API (D09): a thin layer over ``LabService``. It checks who owns the document, says who pays for the model
calls, and adds what the registry knows about the paper."""
from __future__ import annotations

from typing import Any, Callable

from doc_explainer.core.usage import charged_to

from .research import arxiv_id_of
from .schemas import (BuildModelBody, ExperimentBody, LabExperimentDetail, LabExperimentList, LabExperimentOut, LabModelList, LabModelOut,
                      LabProjectList, LabStatus, PaperProject, Spec)


class LabApi:
    def __init__(self, system: Any, owned: Callable[[str, str], dict], guard: Callable[[Callable[[], Any]], Any]):
        self._sys, self._owned, self._guard = system, owned, guard

    @property
    def _lab(self):
        return self._sys.lab

    def status(self) -> LabStatus:
        return LabStatus.model_validate(self._guard(self._lab.status))

    def projects(self) -> LabProjectList:
        return LabProjectList(projects=self._guard(self._lab.projects))

    def paper_project(self, user_id: str, doc_id: str) -> PaperProject:
        self._owned(user_id, doc_id)
        return PaperProject.model_validate(self._guard(lambda: self._lab.paper_project(user_id, doc_id)))

    def set_paper_project(self, user_id: str, doc_id: str, project: str) -> PaperProject:
        self._owned(user_id, doc_id)
        return PaperProject.model_validate(self._guard(lambda: self._lab.set_paper_project(user_id, doc_id, project)))

    def extract_spec(self, user_id: str, doc_id: str) -> Spec:
        self._owned(user_id, doc_id)
        with charged_to(user_id, "lab", doc_id):
            return Spec.model_validate(self._guard(lambda: self._lab.extract_spec(user_id, doc_id)))

    def spec(self, user_id: str, doc_id: str) -> Spec:
        self._owned(user_id, doc_id)
        return Spec.model_validate(self._guard(lambda: self._lab.spec(user_id, doc_id)))

    def update_spec(self, user_id: str, doc_id: str, spec: dict) -> Spec:
        self._owned(user_id, doc_id)
        return Spec.model_validate(self._guard(lambda: self._lab.update_spec(user_id, doc_id, spec)))

    def _paper(self, user_id: str, doc_id: str) -> dict:
        record = self._owned(user_id, doc_id)
        structure = self._guard(lambda: self._sys.structure(doc_id))
        return {"title": record.get("title", ""), "arxiv_id": arxiv_id_of(record.get("filename", ""), structure), "doi": ""}

    def build_model(self, user_id: str, doc_id: str, body: BuildModelBody) -> LabModelOut:
        paper = self._paper(user_id, doc_id)
        with charged_to(user_id, "lab", doc_id):
            return LabModelOut.model_validate(self._guard(lambda: self._lab.build_model(
                user_id, doc_id, paper, body.role, body.idea or "", body.based_on or "", body.name or "")))

    def models(self, user_id: str, doc_id: str) -> LabModelList:
        self._owned(user_id, doc_id)
        return LabModelList(models=self._guard(lambda: self._lab.models(user_id, doc_id)))

    def remove_model(self, user_id: str, doc_id: str, model_id: str) -> None:
        self._owned(user_id, doc_id)
        self._guard(lambda: self._lab.remove_model(user_id, doc_id, model_id))

    def start_experiment(self, user_id: str, doc_id: str, body: ExperimentBody) -> LabExperimentOut:
        self._owned(user_id, doc_id)
        return LabExperimentOut.model_validate(self._guard(lambda: self._lab.start_experiment(
            user_id, doc_id, body.model_ids, body.dataset, body.seeds, body.metric, body.settings, body.data_seed, body.name or "")))

    def experiments(self, user_id: str, doc_id: str) -> LabExperimentList:
        self._owned(user_id, doc_id)
        return LabExperimentList(experiments=self._guard(lambda: self._lab.experiments(user_id, doc_id)))

    def experiment(self, user_id: str, doc_id: str, experiment_id: str) -> LabExperimentDetail:
        self._owned(user_id, doc_id)
        return LabExperimentDetail.model_validate(self._guard(lambda: self._lab.experiment(user_id, doc_id, experiment_id)))
