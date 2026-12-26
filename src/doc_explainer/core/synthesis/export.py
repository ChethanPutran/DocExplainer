"""A comparison as a file. Rows are ``(title, note, cells)``; ``note`` says why a paper has no cells."""
from __future__ import annotations

import csv
import io
from typing import Dict, List, Sequence, Tuple

from .models import BY_READER, NOT_STATED, UNCONFIRMED, UNREAD, Cell, Entry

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
