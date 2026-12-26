"""Which passage of the document a statement of an answer rests on.

``Sources`` numbers the pieces of the document that go into a prompt. The model puts a marker (``[[P3]]``) after a statement;
``MarkerFilter`` takes the markers out of the stream and notes where they stood; ``Sources.cite`` finds the paragraph and the
sentence closest to the statement. A marker for a passage that was not given is dropped. See docs/design/d08-citations.md.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..common.ports import Embedder, Hit
from ..common.structure import DocumentStructure, Node, NodeKind

logger = logging.getLogger(__name__)

MAX_PASSAGE_CHARS = 2000        # what is kept of a paragraph; enough to find it again
_MARKER = re.compile(r"[ \t]*\[{1,2}\s*(P\s?\d+(?:\s*[,;]\s*P?\s?\d+)*)(?:,\s*page\s*\d+)?\s*\]{1,2}")
_BEGUN = re.compile(r"[ \t]*(?:\[{1,2}\s*(?:P[^\[\]\n]{0,40}\]?)?)?$")        # the end of the text may be the start of a marker
_STATEMENT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class Citation:
    at: int                     # position in the text of the answer, behind the statement
    page: Optional[int]         # None: the document has no pages
    section: str
    passage: str                # the paragraph
    sentence: str               # the part of it closest to the statement; "" = not known
    doc_id: str = ""            # of which document, when the question was put to several
    title: str = ""


class MarkerFilter:
    """Takes markers out of a text that arrives in pieces. ``found``: (position in the text without markers, passage number)."""

    def __init__(self):
        self._buf, self._length = "", 0
        self.found: List[Tuple[int, int]] = []

    def feed(self, piece: str) -> str:
        self._buf += piece
        out = self._take_markers()
        begun = _BEGUN.search(self._buf).start()
        out, self._buf = out + self._buf[:begun], self._buf[begun:]
        self._length += begun
        return out

    def finish(self) -> str:
        out = self._take_markers(last=True) + self._buf
        self._length += len(self._buf)
        self._buf = ""
        return out

    def _take_markers(self, last: bool = False) -> str:
        """Release everything up to the last complete marker, without the markers."""
        out = ""
        while True:
            m = _MARKER.search(self._buf)
            if m is None or (not last and m.end() == len(self._buf) and not m.group(0).endswith("]]")):    # "[[P3]": one more may come
                return out
            out += self._buf[:m.start()]
            self._length += m.start()
            self.found += [(self._length, int(n)) for n in re.findall(r"\d+", m.group(1))]
            self._buf = self._buf[m.end():]


@dataclass(frozen=True)
class _From:
    structure: DocumentStructure
    doc_id: str = ""
    title: str = ""


class Sources:
    """The numbered passages of one prompt. They are from ``structure``, or from the one that is given with them."""

    def __init__(self, structure: Optional[DocumentStructure] = None):
        self._own = _From(structure)
        self._nodes: Dict[int, List[Node]] = {}
        self._from: Dict[int, _From] = {}

    def __bool__(self) -> bool:
        return bool(self._nodes)

    def _label(self, nodes: List[Node], origin: Optional[_From] = None) -> str:
        number = len(self._nodes) + 1
        self._nodes[number], self._from[number] = nodes, origin or self._own
        return f"P{number}"

    def number(self, nodes: Sequence[Node], limit: int) -> str:
        """The text of these nodes, one passage each, up to ``limit`` characters."""
        out, used = [], 0
        for n in nodes:
            if used >= limit:
                break
            text = n.text[: limit - used]
            used += len(text) + 2
            out.append(f"[{self._label([n])}, page {n.page_start}] {text}")
        return "\n\n".join(out)

    def number_hits(self, hits: Sequence[Hit], max_chars: int = 6000, structure: Optional[DocumentStructure] = None, doc_id: str = "",
                    title: str = "") -> str:
        """``structure`` with ``doc_id`` and ``title``: the document of these hits, if there are several."""
        origin = _From(structure, doc_id, title) if structure is not None else self._own
        out, used = [], 0
        for h in hits:
            text = h.chunk.text.strip()
            if used + len(text) > max_chars:
                break
            used += len(text)
            nodes = self._nodes_of(h, origin.structure)
            label = f"[{self._label(nodes, origin)}] " if nodes else ""
            out.append(f"{label}({h.chunk.section_path or 'document'}, page {h.chunk.page})\n{text}")
        return "\n\n".join(out) or "(no passages found)"

    @staticmethod
    def _nodes_of(hit: Hit, structure: DocumentStructure) -> List[Node]:
        """What a retrieved piece was made of: paragraphs in a row, sentences of a long one, or a table or figure."""
        chunk = hit.chunk
        if chunk.node_id not in structure:
            return []
        first = structure.node(chunk.node_id)
        if first.kind not in (NodeKind.PARAGRAPH, NodeKind.SENTENCE) or first.parent_id is None:
            return [first]
        row = [n for n in structure.children(first.parent_id)
               if n.kind is first.kind and n.ordinal >= first.ordinal and n.text and n.text in chunk.text]
        return row or [first]

    # ------------------------------------------------------------------ after the answer
    def cite(self, text: str, found: Sequence[Tuple[int, int]], embedder: Embedder) -> List[Citation]:
        """``found`` as noted by the filter, for an answer ``text``."""
        wanted = [(min(at, len(text)), n) for at, n in dict.fromkeys(found) if n in self._nodes]
        if not wanted:
            return []
        choices = {n: self._sentences(self._nodes[n], self._from[n].structure) for _, n in wanted}
        try:
            best = self._closest([(self._statement(text, at), choices[n]) for at, n in wanted], embedder)
        except Exception as e:  # noqa: BLE001 - the answer is already written: do not lose it over its sources
            logger.warning("Could not choose the sentences for the sources of an answer: %s", e)
            best = [None] * len(wanted)
        out: List[Citation] = []
        for (at, n), chosen in zip(wanted, best):
            paragraph, sentence = choices[n][chosen or 0]
            where = sentence or paragraph
            passage, origin = self._paragraph(paragraph), self._from[n]
            citation = Citation(at, where.page_start if origin.structure.page_count > 1 else None,
                                " > ".join(origin.structure.section_path(paragraph.id)), passage[:MAX_PASSAGE_CHARS],
                                sentence.text if sentence is not None and chosen is not None else "", origin.doc_id, origin.title)
            if citation not in out:                          # two markers can lead to one sentence
                out.append(citation)
        return out

    def _paragraph(self, node: Node) -> str:
        return node.text or node.attrs.get("caption", "")

    @staticmethod
    def _sentences(nodes: List[Node], structure: DocumentStructure) -> List[Tuple[Node, Optional[Node]]]:
        """(paragraph, sentence) for each sentence; (node, None) for what has none, like a table."""
        out: List[Tuple[Node, Optional[Node]]] = []
        for n in nodes:
            if n.kind is NodeKind.SENTENCE:
                out.append((structure.node(n.parent_id), n))
                continue
            sentences = [s for s in structure.children(n.id) if s.kind is NodeKind.SENTENCE and s.text]
            out += [(n, s) for s in sentences] or [(n, None)]
        return out

    @staticmethod
    def _statement(text: str, at: int) -> str:
        """The sentence of the answer that ends (or is interrupted) at ``at``."""
        return next((s for s in reversed(_STATEMENT.split(text[:at])) if s.strip()), text[:at])

    @staticmethod
    def _closest(pairs, embedder: Embedder) -> List[int]:
        texts = list(dict.fromkeys([s for s, _ in pairs] + [(s or p).text for _, options in pairs for p, s in options]))
        vectors = dict(zip(texts, embedder.embed(texts)))

        def likeness(a: Sequence[float], b: Sequence[float]) -> float:
            size = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
            return float(sum(x * y for x, y in zip(a, b)) / size) if size else 0.0

        return [max(range(len(options)), key=lambda i: likeness(vectors[statement], vectors[(options[i][1] or options[i][0]).text]))
                for statement, options in pairs]
