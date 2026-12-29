"""What the lab keeps: the spec of a paper's model, links to the graphs built in Modelwright, and experiments (D09).

A spec is plain JSON (it travels to the app and back unchanged), kept in one shape by ``clean_spec``. Every fact has a
``source``: the page and the quote it rests on, and ``stated: false`` when the paper does not say it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

MODALITIES = ("image", "tabular", "text", "timeseries", "audio", "video", "graph", "multimodal", "other")
TASKS = ("classification", "regression", "language_modeling", "masked_language_modeling", "seq2seq", "forecasting",
         "generation", "detection", "segmentation", "other")
ROLES = ("baseline", "variant")
_LIST_LIMIT = 200           # items in one list of a spec; a paper describes far fewer
_TEXT_LIMIT = 2000          # characters in one text of a spec
_QUOTE_LIMIT = 400


class LabError(ValueError):
    """Something the reader should be told, with a stable ``code`` (one of the API's error codes)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class LabModel:
    """A graph in Modelwright built for a paper: the paper's own model (baseline) or a reader's idea (variant)."""
    id: str
    doc_id: str
    graph_id: str
    name: str
    role: str
    idea: str
    based_on: str
    valid: bool
    problems: List[str]
    changes: List[str]
    created_at: float
    project: str = ""           # the Modelwright project it was made in; "" = made before projects were kept: modelwright.project


@dataclass
class LabExperiment:
    id: str
    doc_id: str
    remote_id: str
    name: str
    model_ids: List[str]
    created_at: float
    project: str = ""           # as LabModel.project


# ----------------------------------------------------------------------------- the spec
def _text(value: Any, limit: int = _TEXT_LIMIT) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = ", ".join(f"{k}: {v}" for k, v in value.items()) if isinstance(value, dict) else ", ".join(map(str, value))
    return " ".join(str(value).split())[:limit]


def _page(value: Any) -> Optional[int]:
    try:
        page = int(value)
    except (TypeError, ValueError):
        return None
    return page if page >= 1 else None


def clean_source(raw: Any) -> Dict[str, Any]:
    """``{page, quote, stated, by_reader}``. A source without a quote is never "stated": there is nothing to check."""
    raw = raw if isinstance(raw, dict) else {}
    quote = _text(raw.get("quote"), _QUOTE_LIMIT)
    return {"page": _page(raw.get("page")), "quote": quote, "stated": bool(quote) and raw.get("stated", True) is not False,
            "by_reader": bool(raw.get("by_reader", False))}


def _items(raw: Any) -> List[Dict[str, Any]]:
    return [x for x in raw[:_LIST_LIMIT] if isinstance(x, dict)] if isinstance(raw, list) else []


def _params(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    for key, value in list(raw.items())[:50]:
        if isinstance(value, (int, float, bool)) or value is None:
            out[_text(key, 80)] = value
        else:
            out[_text(key, 80)] = _text(value, 200)
    return out


def _choice(value: Any, allowed: tuple) -> str:
    value = _text(value, 40).lower().replace(" ", "_").replace("-", "_")
    return value if value in allowed else "other"


def _repeat(value: Any) -> int:
    try:
        return max(1, min(int(value), 1000))
    except (TypeError, ValueError):
        return 1


def _block_id(value: Any, index: int, taken: set) -> str:
    base = "".join(ch if ch.isalnum() else "_" for ch in _text(value, 60).lower()).strip("_") or f"block_{index + 1}"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    taken.add(name)
    return name


def clean_spec(raw: Any) -> Dict[str, Any]:
    """The one shape of a spec, whatever the model or a client sent. Unknown keys are dropped; lists are capped."""
    raw = raw if isinstance(raw, dict) else {}
    task = raw.get("task") if isinstance(raw.get("task"), dict) else {}
    taken: set = set()
    blocks = []
    for i, b in enumerate(_items(raw.get("blocks"))):
        blocks.append({"id": _block_id(b.get("id") or b.get("name"), i, taken), "name": _text(b.get("name"), 120),
                       "kind": _text(b.get("kind"), 80), "repeat": _repeat(b.get("repeat", 1)),
                       "after": [_text(a, 60) for a in b.get("after", []) if a][:10] if isinstance(b.get("after"), list) else [],
                       "params": _params(b.get("params")), "description": _text(b.get("description")),
                       "source": clean_source(b.get("source"))})
    known = {b["id"] for b in blocks}
    for b in blocks:                                   # a block can only come after blocks of this spec
        b["after"] = [a for a in b["after"] if a in known and a != b["id"]]

    def port(x: Dict[str, Any]) -> Dict[str, Any]:
        return {"name": _text(x.get("name"), 80), "description": _text(x.get("description")), "shape": _text(x.get("shape"), 120),
                "dtype": _text(x.get("dtype"), 20), "source": clean_source(x.get("source"))}

    def fact(x: Dict[str, Any]) -> Dict[str, Any]:
        return {"name": _text(x.get("name"), 120), "value": _text(x.get("value")), "source": clean_source(x.get("source"))}

    def result(x: Dict[str, Any]) -> Dict[str, Any]:
        return {"metric": _text(x.get("metric"), 120), "value": _text(x.get("value"), 60), "dataset": _text(x.get("dataset"), 120),
                "model": _text(x.get("model"), 120), "source": clean_source(x.get("source"))}

    return {
        "title": _text(raw.get("title"), 300),
        "summary": _text(raw.get("summary")),
        "task": {"modality": _choice(task.get("modality"), MODALITIES), "kind": _choice(task.get("kind"), TASKS)},
        "inputs": [port(x) for x in _items(raw.get("inputs")) if x.get("name")],
        "outputs": [port(x) for x in _items(raw.get("outputs")) if x.get("name")],
        "blocks": blocks,
        "training": [fact(x) for x in _items(raw.get("training")) if x.get("name")],
        "datasets": [fact(x) for x in _items(raw.get("datasets")) if x.get("name")],
        "results": [result(x) for x in _items(raw.get("results")) if x.get("metric")],
        "open_questions": [_text(q, 300) for q in raw.get("open_questions", [])[:_LIST_LIMIT] if _text(q)]
        if isinstance(raw.get("open_questions"), list) else [],
    }


def sourced_parts(spec: Dict[str, Any]):
    """(section, key, item) of every part of a spec that has a source; ``key`` identifies it within its section."""
    for b in spec.get("blocks", []):
        yield "blocks", b["id"], b
    for section, field in (("inputs", "name"), ("outputs", "name"), ("training", "name"), ("datasets", "name"),
                           ("results", "metric")):
        for item in spec.get(section, []):
            key = item[field] if section != "results" else f"{item['metric']}|{item['dataset']}|{item['model']}"
            yield section, key, item
