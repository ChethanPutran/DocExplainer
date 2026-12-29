"""Modelwright over its REST API: the lab's ``ModelStudio`` (D09 §2, contract F in Modelwright's list).

Modelwright is the reader's own service. An address on another computer is refused unless ``modelwright.allow_remote`` is set,
because the graph carries short quotes of the reader's paper. A token, when Modelwright has auth on, comes from the environment.
"""
from __future__ import annotations

import copy
import ipaddress
import logging
import os
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote, urlparse

import httpx

from ..core.lab import LabError

logger = logging.getLogger(__name__)
_LOCAL_NAMES = {"localhost", "localhost.localdomain"}
_ROUTE_MISSING = "Not Found"        # FastAPI's answer for a path it has no route for
_MAY_BUILD = ("developer", "maintainer", "admin")    # Modelwright's roles allowed write and run (its ACTION_ROLE)


def is_local(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", "")
    except (ValueError, AttributeError):
        return response.text[:300]
    if isinstance(detail, list):                # FastAPI's validation errors
        return "; ".join(f"{'.'.join(str(p) for p in d.get('loc', [])[1:])}: {d.get('msg', '')}" for d in detail if isinstance(d, dict))[:1500]
    return str(detail)[:1500]


class HttpModelStudio:
    def __init__(self, url: str, project: str, studio_url: str, timeout: float, token: Optional[str] = None,
                 allow_remote: bool = False, transport: Optional[httpx.BaseTransport] = None, token_env: str = "the token variable"):
        self.url, self._studio_url, self._allow_remote = url.rstrip("/"), studio_url, allow_remote
        self._project, self._has_token, self._token_env = project, bool(token), token_env
        headers = {"X-Project-Id": project}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.Client(base_url=self.url, headers=headers, timeout=timeout, transport=transport)

    @classmethod
    def from_config(cls, cfg: Any) -> "HttpModelStudio":
        token = os.environ.get(cfg.token_env) if cfg.token_env else None
        return cls(cfg.url, cfg.project, cfg.studio_url, cfg.timeout_seconds, token=token, allow_remote=cfg.allow_remote,
                   token_env=cfg.token_env or "the token variable")

    def close(self) -> None:
        self._http.close()

    @property
    def project(self) -> str:
        return self._project

    def within(self, project: str) -> "HttpModelStudio":
        """Shares the connection; only the project of each request changes (D09 §5a)."""
        if project == self._project:
            return self
        other = copy.copy(self)
        other._project = project
        return other

    # ------------------------------------------------------------------ requests
    def _request(self, method: str, path: str, body: Any = None, missing: str = "", ok_statuses: Sequence[int] = ()) -> httpx.Response:
        """The response, or ``LabError``. ``missing``: what to tell the reader when this Modelwright has no such route."""
        if not self._allow_remote and not is_local(self.url):
            raise LabError("lab_unavailable", f"Modelwright's address {self.url} is not on this computer. The graph carries quotes of your "
                                              "paper, so set modelwright.allow_remote: true if you really mean to send it there.")
        try:
            response = self._http.request(method, path, json=body, headers={"X-Project-Id": self._project})
        except httpx.HTTPError as e:
            raise LabError("lab_unavailable", f"Modelwright does not answer at {self.url} ({type(e).__name__}). Start it, for example "
                                              "with MW_PORT=8100 scripts/start_backend.sh in the Modelwright folder.") from e
        if response.is_success or response.status_code in ok_statuses:
            return self._api_answer(response)
        detail = _detail(response)
        if missing and (response.status_code in (405, 501) or (response.status_code == 404 and detail == _ROUTE_MISSING)):
            raise LabError("lab_unsupported", f"{missing} Update Modelwright.")
        if response.status_code in (401, 403):
            raise LabError("lab_failed", f"Modelwright refused the request ({response.status_code}): {detail}. If it has sign-in turned on, "
                                         "put a token in the variable named by modelwright.token_env.")
        raise LabError("lab_failed", f"Modelwright answered {response.status_code} to {method} {path}: {detail}")

    def _api_answer(self, response: httpx.Response) -> httpx.Response:
        """Every route of Modelwright's API answers in JSON. Anything else is another program at that address, most often its web pages
        because the address lacks the API's path: say so, instead of failing later on reading it ("Expecting value ...")."""
        kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if not response.content or kind.endswith("json"):
            return response
        what = "a web page" if "html" in kind else f"{kind or 'something'} instead of JSON"
        raise LabError("lab_unavailable", f"Modelwright's address {self.url} answered with {what}, not its API. The address must be "
                                          f"that of the API, which usually ends in /api/v1 (modelwright.url, or DOC_EXPLAINER_MODELWRIGHT_URL).")

    # ------------------------------------------------------------------ ModelStudio
    def _auth(self) -> Dict[str, Any]:
        """Who Modelwright takes us for in the project, and whether that may build (``write``) and train (``run``).
        ``LabError`` when it cannot be asked at all."""
        response = self._request("GET", "/auth/capabilities", ok_statuses=(401, 403))
        if response.status_code == 401:
            if self._has_token:
                return {"ok": False, "message": f"Modelwright did not accept the token in {self._token_env} (wrong, expired or revoked). "
                                               "Create a new one in Modelwright and put it in .env, then restart Doc Explainer."}
            return {"ok": False, "message": f"Modelwright has sign-in turned on. Create a token in Modelwright (its Access page) and put it in "
                                           f".env as {self._token_env}=lft_..., then restart Doc Explainer."}
        if response.status_code == 403:
            return {"ok": False, "message": f"Modelwright refused this token for project '{self._project}': {_detail(response)}"}
        caps = response.json()
        allowed = caps.get("allowed") or {}
        role = caps.get("project_role") or ""
        auth = {"ok": True, "enabled": bool(caps.get("auth_enabled")), "project": caps.get("project_id", self._project), "role": role,
                "can_build": bool(allowed.get("write")), "can_train": bool(allowed.get("run")), "message": ""}
        needed = (caps.get("required_role") or {})
        if not auth["can_build"] or not auth["can_train"]:
            what = "build or train models" if not auth["can_build"] else "train models"
            want = needed.get("write" if not auth["can_build"] else "run", "developer")
            auth["message"] = (f"In Modelwright project '{auth['project']}' this token's role is {role or 'none'}; to {what} it needs "
                               f"{want}. Ask an admin of the project, or choose another project in the Model tab.")
        return auth

    def status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"reachable": False, "url": self.url, "message": "", "capabilities": None, "auth": None}
        try:
            out["auth"] = self._auth()
        except LabError as e:
            if e.code == "lab_unavailable":             # not there at all: nothing else to ask
                out["message"] = str(e)
                return out
        if out["auth"] is not None and not out["auth"]["ok"]:
            out.update(reachable=True, message=out["auth"]["message"])
            return out
        try:
            out["capabilities"] = self._request("GET", "/model-studio/capabilities", missing="no capabilities").json()
            out.update(reachable=True, message="Modelwright is ready.")
        except LabError as e:
            if e.code == "lab_unsupported":
                try:
                    self._request("GET", "/model-studio/components")
                    out.update(reachable=True, message="Modelwright answers, but does not say yet what it can train (it lacks "
                                                       "GET /model-studio/capabilities).")
                except LabError as inner:
                    out["message"] = str(inner)
            else:
                out["message"] = str(e)
        if out["reachable"] and out["auth"] and out["auth"]["message"]:
            out["message"] = out["auth"]["message"]                  # what the role does not allow matters more than readiness
        return out

    def projects(self) -> List[Dict[str, Any]]:
        answer = self._request("GET", "/projects", missing="This Modelwright cannot list projects (GET /projects).").json()
        out = []
        for p in answer if isinstance(answer, list) else []:
            if isinstance(p, dict) and p.get("id"):
                role = str(p.get("role") or "")
                out.append({"id": str(p["id"]), "name": str(p.get("name") or p["id"]), "role": role,
                            "can_build": role in _MAY_BUILD, "can_train": role in _MAY_BUILD})
        return out

    def components(self) -> List[Dict[str, Any]]:
        return list(self._request("GET", "/model-studio/components").json().get("components") or [])

    def validate(self, package: Dict[str, Any]) -> Dict[str, Any]:
        response = self._request("POST", "/model-studio/validate", {"package": package}, ok_statuses=(422,))
        if response.status_code == 422:                 # not an MGIR package at all: a problem to repair, not a failure
            return {"valid": False, "diagnostics": [{"code": "SCHEMA", "severity": "error",
                                                     "message": f"The package does not fit the MGIR format: {_detail(response)}"}]}
        return response.json()

    def create_graph(self, package: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/model-graphs", {"package": package}).json()

    def get_graph(self, graph_id: str) -> Dict[str, Any]:
        response = self._request("GET", f"/model-graphs/{quote(graph_id, safe='')}", ok_statuses=(404,))
        if response.status_code == 404:
            raise LabError("lab_failed", f"The graph {graph_id} is no longer in Modelwright (it was deleted there).")
        return response.json()

    def open_url(self, graph_id: str) -> str:
        """``{project}`` names the project the graph was made in: Studio otherwise opens it in the project the browser had open, and
        says "not found" (ISS-0087; Modelwright reads ``?project=`` since its PR #490)."""
        return self._studio_url.format(graph_id=quote(graph_id, safe=""), project=quote(self._project, safe=""))

    def start_experiment(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/experiments", body, missing="This Modelwright cannot run experiments yet (POST /experiments).").json()

    def experiment(self, experiment_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/experiments/{quote(experiment_id, safe='')}",
                             missing="This Modelwright cannot report experiments yet (GET /experiments/{id}).").json()
