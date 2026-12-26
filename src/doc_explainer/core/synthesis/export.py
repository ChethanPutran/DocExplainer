"""Comparisons and reviews as files. Rows of a comparison are ``(title, note, cells)``; ``note`` says why a paper has no cells."""
from __future__ import annotations

import csv
import io
import json
import re
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

from ..common.latex import escape
from .models import BY_READER, NOT_STATED, UNCONFIRMED, UNREAD, Cell, Entry
from .review import MARK, NO_SOURCE, OWN, Mark, Review, Section

NAMES = {"problem": "Problem", "method": "Method", "data": "Data", "results": "Results", "limitations": "Limitations", "code": "Code"}
Rows = Sequence[Tuple[str, str, Dict[str, Cell]]]


def _entry(e: Entry) -> str:
    mark = f" (p. {e.page})" if e.page else " (not confirmed)" if e.state == UNCONFIRMED else " (my note)" if e.state == BY_READER else ""
    return e.value + mark


def cell_lines(cell: Cell) -> List[str]:
    if cell.state == UNREAD:
        return ["Not read yet"]
    return ["Not stated"] if cell.state == NOT_STATED else [_entry(e) for e in cell.entries]


def _table(columns: Sequence[str], rows: Rows) -> List[List[List[str]]]:
    return [[[title], *([[note]] + [[""]] * (len(columns) - 1) if note else [cell_lines(cells.get(c, Cell())) for c in columns])] for title, note, cells in rows]


def as_markdown(name: str, columns: Sequence[str], rows: Rows) -> str:
    def plain(text: str) -> str:
        return text.replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;")

    def line(cells: Sequence[Sequence[str]]) -> str:
        return "| " + " | ".join("<br>".join("<br>".join(plain(t).splitlines()) for t in lines) for lines in cells) + " |"
    head = [["Paper"], *([NAMES.get(c, c)] for c in columns)]
    return "\n".join([f"# {' '.join(name.split())}", "", line(head), "|" + " --- |" * len(head), *(line(r) for r in _table(columns, rows))]) + "\n"


def as_csv(columns: Sequence[str], rows: Rows) -> str:
    def harmless(text: str) -> str:
        """A spreadsheet would run what starts with one of these as a formula."""
        return "'" + text if text.lstrip(" ")[:1] in ("=", "+", "-", "@", "\t", "\r", "\n") and text else text
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([harmless(t) for t in ("Paper", *(NAMES.get(c, c) for c in columns))])
    writer.writerows([harmless("\n".join(lines)) for lines in row] for row in _table(columns, rows))
    return out.getvalue()


# ---------------------------------------------------------------------------------------------- a review
def _written(section: Section, marks: Sequence[Mark], words: Callable[[str], str], cite: Callable[[List[str]], str], remark: Callable[[str], str],
             keys: Mapping[str, str]) -> str:
    """The text with citations for its sources, and a remark behind each sentence whose mark the reader has not looked at."""
    def cited(piece: str) -> str:
        out, last = [], 0
        for m in re.finditer(rf"(?:{MARK.pattern})+", piece):
            found = [section.sources[int(n) - 1] for n in re.findall(r"\d+", m.group()) if 0 < int(n) <= len(section.sources)]
            used = list(dict.fromkeys(keys[s.paper_id] for s in found if s.paper_id in keys and s.kind != OWN[0]))      # a note is no statement of the paper
            out += [words(piece[last:m.start()]), cite(used) if used else ""]
            last = m.end()
        return "".join(out) + words(piece[last:])
    out, last = [], 0
    for m in marks:
        if m.id not in section.seen:
            out += [cited(section.text[last:m.end]), remark("no source" if m.kind == NO_SOURCE else f"{m.detail} is not in the source")]
            last = m.end
    return "".join(out) + cited(section.text[last:])


def review_markdown(review: Review, marks: Mapping[str, Sequence[Mark]], keys: Mapping[str, str], bib: str) -> str:
    """For Pandoc: ``[@key]``."""
    parts = [f"---\ntitle: {json.dumps(review.name, ensure_ascii=False)}\nbibliography: {json.dumps(bib)}\n---"]
    for s in review.sections:
        parts += [f"## {s.title}", _written(s, marks.get(s.id, ()), str, lambda used: " [" + "; ".join(f"@{k}" for k in used) + "]",
                                            lambda why: f" <!-- check: {why} -->", keys) if s.text else "<!-- not written yet -->"]
    return "\n\n".join(parts) + "\n"


def review_tex(review: Review, marks: Mapping[str, Sequence[Mark]], keys: Mapping[str, str], bib: str) -> str:
    parts = ["\\documentclass{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage[T1]{fontenc}\n\\title{" + escape(review.name) + "}\n\\begin{document}\n\\maketitle"]
    for s in review.sections:
        parts += [f"\\section{{{escape(s.title)}}}", _written(s, marks.get(s.id, ()), escape, lambda used: "~\\cite{" + ",".join(used) + "}",
                                                             lambda why: f"\n% check: {why}\n", keys) if s.text else "% not written yet"]
    parts.append("\\bibliographystyle{plain}\n\\bibliography{" + bib.removesuffix(".bib") + "}\n\\end{document}")
    return "\n\n".join(parts) + "\n"
