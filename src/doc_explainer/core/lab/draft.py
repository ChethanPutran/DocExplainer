"""From a spec to a Modelwright graph (MGIR), and from a graph and an idea to a variant (D09 §1-2).

The model writes the graph with the component catalog in front of it; Modelwright's validator checks it, and its problems go
back to the model for a few repair rounds. Every node keeps where it comes from (``x-source``: the spec's block and the
page and quote behind it), and the package says which paper it is for (``x-paper``), so the Studio can show it.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..common.ports import JsonLLM
from .ports import ModelStudio
from .spec import spec_text

SYSTEM = ("You build neural network models as graphs for Modelwright, using only the components of its catalog. You copy the "
          "architecture of a paper faithfully and say plainly what you had to choose or could not express. Answer with one JSON "
          "object only.")
NAME_LIMIT = 100            # Modelwright's limit for a graph's name
SKIPPED_CATEGORIES = {"external"}
_SUMMARY = 90

MGIR = """An MGIR package is JSON like this:
{"name": "...",
 "symbols": {"B": {"kind": "dim", "min": 1, "example": 8}, "T": {"kind": "dim", "min": 1, "max": 512, "example": 128}},
 "definitions": {"Model": {
    "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, 32, 32]}}],
    "outputs": [{"name": "logits"}],
    "nodes": [{"id": "stem", "op": "core.nn.Conv2d@1", "params": {"in_channels": 3, "out_channels": 32, "kernel_size": 3, "padding": 1},
               "label": "Stem", "x-block": "stem"},
              {"id": "head", "op": "core.nn.Linear@1", "params": {"in_features": 32, "out_features": 10}, "label": "Classifier", "x-block": "head"}],
    "edges": [{"src": "$in:x", "dst": "stem:x"}, {"src": "stem:out", "dst": "head:x"}, {"src": "head:out", "dst": "$out:logits"}]}},
 "submodels": {"model": {"definition": "Model"}}}
Rules:
- "op" is a component id from the catalog, exactly as written there (with its @version).
- Node ids are short lower_snake_case names, unique, never a Python keyword.
- An edge goes from "node:output_port" (or "$in:input_name") to "node:input_port" (or "$out:output_name"); ports are the ones the
  catalog lists (a component's output is "out" unless the catalog names others). A component with two inputs (add, concat) gets
  one edge into each.
- Parameters marked * are required; give the paper's sizes. Shapes use the symbols ("B" for the batch).
- Write a block that repeats N times as N nodes (or N groups of nodes), with numbered ids.
- Every node has "x-block": the id of the spec block it implements."""

_DRAFT = """Build this model as an MGIR package.

THE SPEC (what the paper says; "stated": false means the paper does not say it)
%(spec)s

%(capabilities)sTHE CATALOG (id (label) inputs; parameters, * = required; what it does)
%(catalog)s

%(mgir)s

Answer: {"package": the MGIR package,
 "notes": ["each choice you made that the spec does not state"],
 "cannot_build": ["each part of the paper's model the catalog cannot express, and what you used instead"]}"""

_VARIANT = """The reader wants to try an idea on the model of a paper. Change the graph to carry out the idea, and nothing else.

THE IDEA
%(idea)s

THE PAPER'S MODEL (MGIR package)
%(package)s

WHAT THE PAPER SAYS ABOUT IT
%(spec)s

%(capabilities)sTHE CATALOG (id (label) inputs; parameters, * = required; what it does)
%(catalog)s

%(mgir)s
- Keep the ids of nodes you do not change. A node you add has "x-block": "idea".

Answer: {"package": the whole changed MGIR package,
 "changes": ["each change you made, one line each"],
 "notes": ["each choice the idea leaves open that you made"],
 "cannot_build": ["each part of the idea the catalog cannot express, and what you used instead"]}"""

_REPAIR = """Modelwright found these problems in the graph you wrote:
%(problems)s

THE GRAPH
%(package)s

THE CATALOG
%(catalog)s

%(mgir)s

Fix every problem and keep everything else. Answer: {"package": the whole corrected MGIR package, "notes": ["what you changed"]}"""


def compact_catalog(components: List[Dict[str, Any]]) -> str:
    """One line per usable component: enough to choose it and fill it in, a few hundred characters each."""
    lines = []
    for c in components:
        if not c.get("available", True) or c.get("category") in SKIPPED_CATEGORIES or not c.get("id"):
            continue
        schema = c.get("params_schema") or {}
        props, required = schema.get("properties") or {}, set(schema.get("required") or [])
        params = []
        for name in schema.get("x-order") or list(props):
            p = props.get(name, {})
            kind = p.get("x-kind") or p.get("type") or "any"
            if "enum" in p:
                kind = "|".join(map(str, p["enum"]))
            text = f"{name}:{kind}{'*' if name in required else ''}"
            if "default" in p:
                text += f"={json.dumps(p['default'])}"
            params.append(text)
        ins = ", ".join(f"{i.get('name')}{i.get('shape', '')}" for i in c.get("inputs") or [])
        outs = [o.get("name") for o in c.get("outputs") or [] if o.get("name")]
        out_text = f" -> {', '.join(outs)}" if outs and outs != ["out"] else ""
        summary = " ".join(str(c.get("summary", "")).split())[:_SUMMARY]
        lines.append(f"{c['id']} ({c.get('label', '')}) in: {ins}{out_text}; {', '.join(params) or 'no parameters'}; {summary}")
    return "\n".join(lines)


def _capabilities(status: Optional[Dict[str, Any]]) -> str:
    caps = (status or {}).get("capabilities")
    return f"WHAT THIS MODELWRIGHT CAN TRAIN\n{json.dumps(caps, ensure_ascii=False)[:3000]}\n\n" if caps else ""


def problems_of(report: Dict[str, Any]) -> List[str]:
    out = []
    for d in report.get("diagnostics") or []:
        if d.get("severity", "error") != "error":
            continue
        where = f"{d['node']}: " if d.get("node") else ""
        out.append(f"{where}{d.get('message', d.get('code', 'problem'))}")
    if not out and not report.get("valid", False):
        out.append("Modelwright says the graph is not valid but gave no reason.")
    return out


def _strings(value: Any) -> List[str]:
    return [" ".join(str(v).split())[:500] for v in value if str(v).strip()][:50] if isinstance(value, list) else []


@dataclass
class Draft:
    package: Dict[str, Any]
    valid: bool
    problems: List[str]
    notes: List[str] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)


def _block_sources(spec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {b["id"]: {"block": b["id"], "page": b["source"]["page"], "quote": b["source"]["quote"], "stated": b["source"]["stated"]}
            for b in spec.get("blocks", [])}


def finisher(spec: Dict[str, Any], paper: Dict[str, Any], name: str,
             baseline: Optional[Dict[str, Any]] = None) -> Callable[[Any], Dict[str, Any]]:
    """What turns the model's package into the one that is saved: complete, named, every node with its source."""
    sources = _block_sources(spec)
    kept: Dict[str, Any] = {}
    for definition in (baseline or {}).get("definitions", {}).values():
        for node in definition.get("nodes", []):
            if isinstance(node, dict) and "x-source" in node:
                kept[node.get("id")] = node["x-source"]

    def finish(raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict) or not isinstance(raw.get("definitions"), dict) or not raw["definitions"]:
            raise ValueError("The model did not write a graph (an MGIR package with definitions).")
        package = copy.deepcopy(raw)
        package.pop("id", None)
        package["name"] = name[:NAME_LIMIT] or "model"
        if not isinstance(package.get("submodels"), dict) or not package["submodels"]:
            package["submodels"] = {"model": {"definition": next(iter(package["definitions"]))}}
        for definition in package["definitions"].values():
            for node in definition.get("nodes", []) if isinstance(definition, dict) else []:
                if not isinstance(node, dict):
                    continue
                block = node.pop("x-block", None)
                if block in sources:
                    node["x-source"] = dict(sources[block])
                elif node.get("id") in kept and "x-source" not in node:
                    node["x-source"] = kept[node["id"]]
                elif block == "idea" or (baseline is not None and "x-source" not in node):
                    node["x-source"] = {"page": None, "quote": "", "stated": False, "from_idea": True}
        package["x-paper"] = dict(paper)
        return package
    return finish


def _run(llm: JsonLLM, studio: ModelStudio, first: str, finish: Callable[[Any], Dict[str, Any]], catalog: str, rounds: int) -> Draft:
    answer = llm.ask_json(SYSTEM, first)
    package = finish(answer.get("package"))
    notes = _strings(answer.get("notes")) + [f"Not expressible: {x}" for x in _strings(answer.get("cannot_build"))]
    changes = _strings(answer.get("changes"))
    report = studio.validate(package)
    for _ in range(rounds):
        if report.get("valid"):
            break
        text = _REPAIR % {"problems": "\n".join(f"- {p}" for p in problems_of(report)), "catalog": catalog, "mgir": MGIR,
                          "package": json.dumps(package, ensure_ascii=False)}
        answer = llm.ask_json(SYSTEM, text)
        try:
            package = finish(answer.get("package"))
        except ValueError:
            break                                   # keep the last graph that was written: the reader can fix it in the Studio
        report = studio.validate(package)
    valid = bool(report.get("valid"))
    return Draft(package, valid, [] if valid else problems_of(report), notes, changes)


def draft_baseline(llm: JsonLLM, studio: ModelStudio, spec: Dict[str, Any], paper: Dict[str, Any], name: str,
                   status: Optional[Dict[str, Any]], rounds: int) -> Draft:
    catalog = compact_catalog(studio.components())
    first = _DRAFT % {"spec": spec_text(spec), "capabilities": _capabilities(status), "catalog": catalog, "mgir": MGIR}
    return _run(llm, studio, first, finisher(spec, paper, name), catalog, rounds)


def draft_variant(llm: JsonLLM, studio: ModelStudio, spec: Dict[str, Any], baseline: Dict[str, Any], idea: str,
                  paper: Dict[str, Any], name: str, status: Optional[Dict[str, Any]], rounds: int) -> Draft:
    catalog = compact_catalog(studio.components())
    shown = {k: v for k, v in baseline.items() if k not in ("layout", "x-paper")}
    first = _VARIANT % {"idea": idea, "package": json.dumps(shown, ensure_ascii=False), "spec": spec_text(spec),
                        "capabilities": _capabilities(status), "catalog": catalog, "mgir": MGIR}
    return _run(llm, studio, first, finisher(spec, paper, name, baseline=baseline), catalog, rounds)
