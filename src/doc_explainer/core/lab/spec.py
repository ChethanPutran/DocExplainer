"""From a paper to a spec of its model: what goes into the prompt, the prompt, and the check of every quote (D09 §1-2).

The model is asked for a short quote behind each fact. It may misquote or invent one, so every quote is looked for in the
paper, comparing letters and digits only (as the viewers do, ``passage.py``): found, the fact is "stated" on the page
where the quote is; not found, the quote is dropped and the fact is marked "not stated".
"""
from __future__ import annotations

import bisect
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import MODALITIES, TASKS, clean_spec, sourced_parts
from .ports import Passage

_FIRST = re.compile(r"abstract|model|method|approach|architecture|network|design|training|experiment|setup|implementation|"
                    r"hyper|result|evaluation|dataset|details", re.I)
MIN_QUOTE = 12              # letters and digits: anything shorter would be found by chance
_ENDS = 30                  # a long quote is also found by its beginning and end (a page break or an equation inside it)

SYSTEM = ("You read research papers and write down, precisely, the model a paper proposes, so that someone can build and train "
          "it. You never guess silently: what the paper does not say goes into open_questions. Answer with one JSON object only.")

_SHAPE = """{
  "title": "the paper's title",
  "summary": "two sentences: what the model is and what it is for",
  "task": {"modality": "one of %(modalities)s", "kind": "one of %(tasks)s"},
  "inputs":  [{"name": "x", "description": "...", "shape": "[B, 3, 224, 224] or [B, T] ...", "dtype": "float32 | int64", "source": SOURCE}],
  "outputs": [{"name": "logits", "description": "...", "shape": "[B, 1000]", "dtype": "float32", "source": SOURCE}],
  "blocks": [{"id": "short_snake_case_id", "name": "Patch embedding", "kind": "convolution | attention | mlp | norm | embedding | ...",
              "repeat": 1, "after": ["id of the block(s) it takes its input from"], "params": {"d_model": 512, "heads": 8},
              "description": "what it computes, with the paper's equations in words", "source": SOURCE}],
  "training": [{"name": "optimizer | learning rate | schedule | batch size | epochs | loss | regularization | ...", "value": "...", "source": SOURCE}],
  "datasets": [{"name": "ImageNet-1k", "value": "how it is used (training, evaluation, size, splits)", "source": SOURCE}],
  "results": [{"metric": "top-1 accuracy", "value": "81.2", "dataset": "ImageNet-1k", "model": "the variant that got it", "source": SOURCE}],
  "open_questions": ["what you would need to know to build it but the paper does not say"]
}
SOURCE is {"page": the page number shown before the text, "quote": "the words of the paper that say it, copied exactly, at most 30 words"}.
Leave "quote" empty when the paper does not say it; then the value is your suggestion and must be a usual choice."""


def normalize(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def select(passages: Sequence[Passage], limit: int) -> List[Passage]:
    """The passages that go into the prompt, in reading order: all of them when they fit, else the sections about the model,
    its training and its results first, then the rest, until ``limit`` characters."""
    if sum(len(p.text) for p in passages) <= limit:
        return list(passages)
    first = [i for i, p in enumerate(passages) if _FIRST.search(p.heading)]
    order = first + [i for i in range(len(passages)) if i not in set(first)]
    chosen, used = set(), 0
    for i in order:
        size = len(passages[i].text)
        if used + size > limit:
            continue
        chosen.add(i)
        used += size
    return [passages[i] for i in sorted(chosen)]


def prompt(passages: Sequence[Passage], limit: int) -> str:
    lines, heading = [], None
    for p in select(passages, limit):
        if p.heading != heading:
            heading = p.heading
            if heading:
                lines.append(f"\n## {heading}")
        lines.append(f"[page {p.page}] {p.text}")
    shape = _SHAPE % {"modalities": " | ".join(MODALITIES), "tasks": " | ".join(TASKS)}
    return ("Write down the model this paper proposes (its main model; others only as results). Give every layer or block in the order "
            "data flows, with the sizes the paper gives. Use this JSON shape:\n" + shape + "\n\nTHE PAPER\n" + "\n".join(lines))


class Finder:
    """Finds a quote in the paper, comparing letters and digits only."""

    def __init__(self, passages: Sequence[Passage]):
        parts, self._starts, self._pages, at = [], [], [], 0
        for p in passages:
            text = normalize(p.text)
            if not text:
                continue
            parts.append(text)
            self._starts.append(at)
            self._pages.append(p.page)
            at += len(text)
        self._text = "".join(parts)

    def _page_at(self, offset: int) -> int:
        return self._pages[bisect.bisect_right(self._starts, offset) - 1]

    def find(self, quote: str) -> Optional[int]:
        """The page the quote is on, or None."""
        q = normalize(quote)
        if len(q) < MIN_QUOTE or not self._text:
            return None
        at = self._text.find(q)
        if at >= 0:
            return self._page_at(at)
        if len(q) >= 2 * _ENDS:
            head, tail = q[:_ENDS], q[-_ENDS:]
            at = self._text.find(head)
            while at >= 0:
                end = self._text.find(tail, at + _ENDS)
                if end < 0:
                    break
                if end - at <= 2 * len(q):
                    return self._page_at(at)
                at = self._text.find(head, at + 1)
        return None


def verify(spec: Dict[str, Any], passages: Sequence[Passage]) -> Tuple[Dict[str, Any], int]:
    """The spec with each source checked against the paper, and how many quotes were dropped."""
    finder, dropped = Finder(passages), 0
    for _, _, item in sourced_parts(spec):
        source = item["source"]
        if not source["quote"]:
            source.update(stated=False, page=None if not source["by_reader"] else source["page"])
            continue
        page = finder.find(source["quote"])
        if page is None:
            dropped += 1
            source.update(quote="", stated=False, page=None)
        else:
            source.update(page=page, stated=True)
    return spec, dropped


def read(answer: Dict[str, Any], passages: Sequence[Passage]) -> Dict[str, Any]:
    """The model's answer as a checked spec. An answer with no block is refused: there would be nothing to build."""
    spec, dropped = verify(clean_spec(answer), passages)
    if not spec["blocks"]:
        raise ValueError("The model found no layers or blocks in this paper. If the paper does describe a model, try again.")
    if dropped:
        spec["open_questions"].append(f"{dropped} statement(s) could not be found in the paper and are marked as not stated; check them.")
    return spec


def spec_text(spec: Dict[str, Any]) -> str:
    """The spec as compact JSON for a later prompt (quotes left out: the facts are what matter there)."""
    def strip(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: (({"page": v.get("page"), "stated": v.get("stated")}) if k == "source" else strip(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    return json.dumps(strip(spec), ensure_ascii=False)
