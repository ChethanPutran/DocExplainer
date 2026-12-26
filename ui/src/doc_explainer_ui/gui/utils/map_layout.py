"""Where papers stand on the map (docs/design/d21-place-papers.md, section 7). Plain numbers, no Qt."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

WIDTH, HEIGHT = 200, 62             # of a paper
GAP_X, GAP_Y, BETWEEN_ROWS = 190, 16, 34       # the texts of the lines stand between the columns
UNPLACED = ""                       # the row of papers without an area
_ARXIV_YEAR = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}$")


@dataclass
class Layout:
    at: Dict[str, Tuple[float, float]] = field(default_factory=dict)            # paper id -> its upper left corner
    columns: List[Tuple[str, float]] = field(default_factory=list)              # heading, x
    rows: List[Tuple[str, float, float]] = field(default_factory=list)          # heading, y, height
    left_out: int = 0                                                           # papers that are not on the map


def year_of(paper: dict) -> int:
    """The year the reader gave, else that of the arXiv id; 0 = not known."""
    found = _ARXIV_YEAR.match(paper["arxiv_id"] or "")
    return paper["year"] or (2000 + int(found.group(1)) if found else 0)


def main_area(paper: dict, areas: Sequence[dict]) -> str:
    known = {a["id"] for a in areas}
    return next((a for a in paper.get("areas", ()) if a in known), UNPLACED)


def _placed(cells: Dict[Tuple[str, int], List[dict]], rows: Sequence[Tuple[str, str]], columns: Sequence[str]) -> Layout:
    out = Layout(columns=[(name, i * (WIDTH + GAP_X)) for i, name in enumerate(columns)])
    y = 0.0
    for key, name in rows:
        most = max(len(cells.get((key, c), ())) for c in range(len(columns)))
        height = most * (HEIGHT + GAP_Y) - GAP_Y
        out.rows.append((name, y, height))
        for c in range(len(columns)):
            for i, paper in enumerate(cells.get((key, c), ())):
                out.at[paper["id"]] = (out.columns[c][1], y + i * (HEIGHT + GAP_Y))
        y += height + BETWEEN_ROWS
    return out


def by_change(papers: Sequence[dict], relations: Sequence[dict], areas: Sequence[dict]) -> Layout:
    """Years from left to right, areas from top to bottom. Of the papers without a place, only those a relation names are shown."""
    named = {i for r in relations for i in (r["paper_id"], r["earlier_id"])}
    shown = [p for p in papers if main_area(p, areas) or p["id"] in named]
    if not shown:
        return Layout(left_out=len(papers))
    years = sorted({year_of(p) for p in shown})     # an unknown year stands first: mostly earlier works that were added by their title
    cells: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for p in sorted(shown, key=lambda p: (p["arxiv_id"] or "9", p["title"])):
        cells[main_area(p, areas), years.index(year_of(p))].append(p)
    used = {key for key, _ in cells}
    rows = [(a["id"], a["name"]) for a in areas if a["id"] in used] + [(UNPLACED, "No area yet")] * (UNPLACED in used)
    out = _placed(cells, rows, [str(y) if y else "Year not known" for y in years])
    out.left_out = len(papers) - len(shown)
    return out


def by_prerequisites(papers: Sequence[dict], needs: Sequence[Tuple[str, str]]) -> Layout:
    """What comes first stands left. ``needs``: (paper, prerequisite), without circles. Papers without a link are left out."""
    known = {p["id"] for p in papers}
    before: Dict[str, List[str]] = defaultdict(list)
    for paper, first in needs:
        if paper in known and first in known:
            before[paper].append(first)
    linked = set(before) | {i for ids in before.values() for i in ids}
    depth: Dict[str, int] = {}
    for p in papers:                                        # in reading order: what a paper needs came earlier
        if p["id"] in linked:
            depth[p["id"]] = max((depth.get(i, 0) + 1 for i in before.get(p["id"], ())), default=0)
    if not depth:
        return Layout(left_out=len(papers))
    cells: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for p in papers:
        if p["id"] in depth:
            cells["", depth[p["id"]]].append(p)
    out = _placed(cells, [("", "")], ["Read first", *("Then" for _ in range(max(depth.values())))])
    out.left_out = len(papers) - len(depth)
    return out
