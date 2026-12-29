"""What the lab needs from the rest of the system, as Protocols; ``orchestrator`` supplies them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol


@dataclass(frozen=True)
class Passage:
    """A paragraph of the paper (or a table, an equation), in reading order, with the heading of its section."""
    page: int
    heading: str
    text: str


class PaperText(Protocol):
    def passages(self, doc_id: str) -> List[Passage]:
        """The paper up to its reference list."""
        ...


class ModelStudio(Protocol):
    """Modelwright. Each method raises ``LabError`` with ``lab_unavailable``, ``lab_unsupported`` or ``lab_failed``.

    Every request goes to one Modelwright project: ``project`` (``modelwright.project``) unless the studio came from ``within``."""

    project: str

    def within(self, project: str) -> "ModelStudio":
        """The same Modelwright, with every request sent to ``project`` (D09 §5a)."""
        ...

    def projects(self) -> List[Dict[str, Any]]:
        """The projects the token can open: ``[{id, name, role, can_build, can_train}]``."""
        ...

    def status(self) -> Dict[str, Any]:
        """``{reachable, url, message, capabilities, auth}``; never raises. ``auth``: ``{ok, enabled, project, role, can_build, can_train,
        message}`` (only ``ok`` and ``message`` when the token was refused), None when it could not be asked."""
        ...

    def components(self) -> List[Dict[str, Any]]:
        """The component catalog (``GET /model-studio/components``, its ``components``)."""
        ...

    def validate(self, package: Dict[str, Any]) -> Dict[str, Any]:
        """``{valid, diagnostics: [{code, message, severity, node?}]}``. A package Modelwright cannot read is invalid, not an error."""
        ...

    def create_graph(self, package: Dict[str, Any]) -> Dict[str, Any]:
        """The stored graph's summary, with its ``id``."""
        ...

    def get_graph(self, graph_id: str) -> Dict[str, Any]:
        """``{id, name, revision, package, ...}``."""
        ...

    def open_url(self, graph_id: str) -> str:
        """Where the reader opens the graph in the Studio."""
        ...

    def start_experiment(self, body: Dict[str, Any]) -> Dict[str, Any]:
        ...

    def experiment(self, experiment_id: str) -> Dict[str, Any]:
        ...
