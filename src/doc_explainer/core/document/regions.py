"""Where the equations, figures and tables of a PDF page are (docs/design/d14-equations-and-figures.md). No model.

They are found when a page is looked at and are not part of the structure: a new node there would move the place of everything after it, and with
it positions, passages and the knowledge graph."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import pymupdf

VERSION = 1                     # of the rules: what was stored for another one is found again
EQUATION, FIGURE, TABLE = "equation", "figure", "table"
Box = Tuple[float, float, float, float]

_MATH_FONT = re.compile(r"CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EUSM|RSFS|MATH|SYMBOL|STIXSIZE|MTMI|MTSY|MTEX|TXSY|TXMI|TXEX|PXSY|PXMI|LMMI|LMSY|LMEX|NEWTXMI", re.I)
_MATH_SIGN = re.compile(r"[=≈≤≥<>∈∼∝≡→←↦∑∏∫√∂∇±×·⊙⊗⊕∥|]")
_LABEL = re.compile(r"\(\s*((?:[A-Z]\.?)?\d+(?:\.\d+)*[a-z]?)\s*\)\s*$")
_CAPTION = re.compile(r"^\s*(figure|fig\.?|table)\s*((?:[A-Z]\.?)?\d+(?:\.\d+)*[a-z]?)\s*(?:[.:|\-–—]|$|\s+[A-Z])", re.I)
_ALGORITHM = re.compile(r"^\s*algorithm\s*\d+", re.I)
_WORD = re.compile(r"[(\"“'‘]?[A-Za-z][a-z\-]+[)\"”'’.,;:]*")    # a whole word, so not "softmax(QK" or "MultiHead(Q,"
MATH_SHARE = 0.4                # of the characters of a line that stands alone
NEAR = 5.0                      # points between the lines of one equation
MIN_FIGURE = 20.0               # points; smaller is an ornament


@dataclass(frozen=True)
class Region:
    id: str
    kind: str                   # equation | figure | table
    page: int                   # from 1
    bbox: Box                   # points, from the top left corner of the page
    text: str = ""              # what can be read in it; for a figure or table, its caption
    label: str = ""             # the number of the equation, figure or table
    above: str = ""             # equation: the line of running text before it, and after it; to find it in the text
    below: str = ""


@dataclass
class _Line:
    box: Box
    text: str
    math: float                 # share of the characters in a mathematical font
    prose: bool


def _union(boxes: Iterable[Box]) -> Box:
    boxes = list(boxes)
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _shared(a0: float, a1: float, b0: float, b1: float) -> float:
    """How much two intervals share, of the shorter one."""
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(min(a1 - a0, b1 - b0), 1e-6)


def _across(a: Box, b: Box) -> float:
    return _shared(a[0], a[2], b[0], b[2])


def _level(a: Box, b: Box) -> float:
    return _shared(a[1], a[3], b[1], b[3])


def _inside(a: Box, b: Box) -> bool:
    x, y = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] - 2 <= x <= b[2] + 2 and b[1] - 2 <= y <= b[3] + 2


def _lines(page) -> List[_Line]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", ()):
            if abs(line["dir"][0]) < 0.9:                           # written upwards: a margin note or an axis
                continue
            spans = [s for s in line["spans"] if s["text"].strip()]
            chars = sum(len(s["text"].strip()) for s in spans)
            if not chars:
                continue
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            math = sum(len(s["text"].strip()) for s in spans if _MATH_FONT.search(s["font"])) / chars
            words = sum(bool(_WORD.fullmatch(w)) for w in text.split())
            out.append(_Line(tuple(line["bbox"]), text, math, words >= 4 and words * 3 >= len(text.split())))
    return out


# ----------------------------------------------------------------------------- equations
def _column(box: Box, width: float) -> int:
    """0 = left, 1 = right, 2 = across both."""
    return 0 if box[2] <= width / 2 + 8 else 1 if box[0] >= width / 2 - 8 else 2


def _running(lines: Sequence[_Line], width: float) -> List[_Line]:
    """The lines of paragraphs: prose, and lines full of symbols that stand in a paragraph (they begin at its edge, right below or above it)."""
    running = [ln for ln in lines if ln.prose]
    edges = {}
    for side in (0, 1, 2):
        starts = [round(ln.box[0]) for ln in running if _column(ln.box, width) == side]
        edge = max(set(starts), key=starts.count, default=None)
        if edge is not None and starts.count(edge) >= 3:
            edges[side] = edge
    rest, grown = [ln for ln in lines if not ln.prose], True
    while grown:
        grown = False
        for ln in list(rest):
            if any(abs(ln.box[0] - e) <= 3 for e in edges.values()) and not _LABEL.search(ln.text) and any(
                    _across(ln.box, p.box) > 0.5 and -9 < max(ln.box[1], p.box[1]) - min(ln.box[3], p.box[3]) < 3 for p in running):
                rest = [x for x in rest if x is not ln]
                running.append(ln)
                grown = True
    return running


def _equations(lines: Sequence[_Line], width: float, taken: Sequence[Box], rules: Sequence[Box] = ()) -> List[Tuple[Box, str, str, str, str]]:
    lines = [ln for ln in lines if not any(_inside(ln.box, t) for t in taken)]
    running = _running(lines, width)
    known = {id(ln) for ln in running}
    sides = [_column(p.box, width) for p in running]
    two = sides.count(0) > 3 and sides.count(1) > 3

    def in_a_sentence(ln: _Line) -> bool:
        """Level with a line of running text in the same column: a formula in a sentence, or a piece of one."""
        side = _column(ln.box, width)
        return any(_level(ln.box, p.box) > 0.5 and (not two or 2 in (side, other) or side == other) for p, other in zip(running, sides))

    apart = [ln for ln in lines if id(ln) not in known and not in_a_sentence(ln)]
    seeds = [ln for ln in apart if ln.math >= MATH_SHARE or (ln.math > 0.05 and _MATH_SIGN.search(ln.text))]
    groups: List[List[_Line]] = [[ln] for ln in seeds]

    def together(a: Box, b: Box, sides: Tuple[int, int]) -> bool:
        if two and {0, 1} == set(sides):
            return False
        return _level(a, b) > 0.3 or (max(a[1], b[1]) - min(a[3], b[3]) < NEAR and _across(a, b) > 0)

    def join() -> None:
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                for j in range(len(groups) - 1, i, -1):
                    a, b = _union(x.box for x in groups[i]), _union(x.box for x in groups[j])
                    if together(a, b, (_column(a, width), _column(b, width))):
                        groups[i] += groups.pop(j)
                        merged = True
    join()
    rest = [ln for ln in apart if not any(ln is s for s in seeds)]
    for ln in rest:                                                 # names of functions, limits and numbers in an ordinary font
        for g in groups:
            box = _union(x.box for x in g)
            if together(box, ln.box, (_column(box, width), _column(ln.box, width))) and _level(box, ln.box) > 0.3:
                g.append(ln)
                break
    join()
    found = []
    for g in groups:
        g.sort(key=lambda x: (round(x.box[1] / 4), x.box[0]))
        box, text = _union(x.box for x in g), " ".join(x.text for x in g)
        if sum(_inside(r, box) and r[2] - r[0] > 0.8 * (box[2] - box[0]) for r in rules) >= 2:
            continue                                                # a table without a caption
        labels = [m.group(1) for x in g if x.box[2] > box[2] - 12 and (m := _LABEL.search(x.text))]
        label = labels[0] if len(labels) == 1 else f"{labels[0]}-{labels[-1]}" if labels else ""
        symbols = sum(len(x.text) * x.math for x in g)
        if (label and symbols >= 2) or (symbols >= 4 and _MATH_SIGN.search(text) and box[2] - box[0] > 40):
            found.append((box, text, label, *_around(box, running, width)))
    return found


def _around(box: Box, running: Sequence[_Line], width: float) -> Tuple[str, str]:
    near = [ln for ln in running if len(ln.text) >= 12 and (_across(ln.box, box) > 0 or _column(ln.box, width) == _column(box, width))]
    middle = (box[1] + box[3]) / 2
    before = [ln for ln in near if (ln.box[1] + ln.box[3]) / 2 < middle]
    after = [ln for ln in near if (ln.box[1] + ln.box[3]) / 2 > middle]
    return (max(before, key=lambda ln: ln.box[3]).text if before else "", min(after, key=lambda ln: ln.box[1]).text if after else "")


# ----------------------------------------------------------------------------- figures and tables
def _captions(page) -> List[Tuple[str, str, Box, str]]:
    """(kind, number, box, text)."""
    out = []
    for block in page.get_text("blocks"):
        m = _CAPTION.match(block[4]) if block[6] == 0 else None
        if m:
            out.append((TABLE if m.group(1).lower() == "table" else FIGURE, m.group(2), tuple(block[:4]), " ".join(block[4].split())))
    return out


def _graphics(page) -> List[Box]:
    boxes = [tuple(i["bbox"]) for i in page.get_image_info()]
    boxes += [tuple(d["rect"]) for d in page.get_drawings()]
    area = page.rect
    return [b for b in boxes if b[2] > 0 and b[3] > 0 and b[0] < area.width and b[1] < area.height
            and not (b[2] - b[0] > 0.95 * area.width and b[3] - b[1] > 0.95 * area.height)]         # the background of the page


def _beside(caption: tuple, others: Sequence[tuple], lines: Sequence[_Line], graphics: Sequence[Box], page, above: bool) -> Optional[Box]:
    """What stands between a caption and the running text (or another caption) on one side of it."""
    kind, _, box, _ = caption
    side_of, width = _column(box, page.rect.width), page.rect.width
    side = ((0.0, width / 2), (width / 2, width), (0.0, width))[side_of]

    def here(b: Box) -> bool:
        return _shared(side[0], side[1], b[0], b[2]) > 0.5

    def rule(b: Box) -> bool:
        """A line across the column, as under the head of a page. In a table it belongs to it."""
        return b[3] - b[1] < 2 and b[2] - b[0] > 0.6 * (side[1] - side[0])
    walls = [ln.box for ln in lines if ln.prose and here(ln.box) and ln.box[2] - ln.box[0] > 0.55 * (side[1] - side[0]) - 30]
    walls += [o[2] for o in others if o is not caption and here(o[2])]
    if kind == FIGURE:
        drawings = [g for g in graphics if not rule(g)]
        walls += [g for g in graphics if rule(g) and here(g) and not any(_inside(g, d) for d in drawings)]     # (a plot has lines like that too)
        graphics = drawings
    if above:
        space = (side[0], max([w[3] for w in walls if w[3] <= box[1] + 2], default=0.0), side[1], box[1])
    else:
        space = (side[0], box[3], side[1], min([w[1] for w in walls if w[1] >= box[3] - 2], default=page.rect.height))
    drawn = [g for g in graphics if here(g) and space[1] - 4 <= (g[1] + g[3]) / 2 <= space[3] + 4 and g[1] >= space[1] - 12 and g[3] <= space[3] + 12
             and (side_of == 2 or g[2] - g[0] < 0.6 * width)]
    if not drawn:
        return None
    area = _union(drawn)
    wide, high = area[2] - area[0], area[3] - area[1]
    if wide < MIN_FIGURE or high < MIN_FIGURE:
        return None
    words = [ln.box for ln in lines if here(ln.box) and ln.box[1] >= space[1] - 1 and ln.box[3] <= space[3] + 1
             and area[1] - 20 <= (ln.box[1] + ln.box[3]) / 2 <= area[3] + 20]
    if kind == TABLE and len(words) < 3:
        return None
    x0, y0, x1, y1 = _union([area, *words])
    return x0, max(y0, space[1]), x1, min(y1, space[3])


def _pictures(page, lines: Sequence[_Line]) -> List[Tuple[str, Box, str, str]]:
    """Captions stand above or below, by kind and all alike on a page: the way in which most captions get something of their own is taken."""
    captions, graphics, best = _captions(page), _graphics(page), []
    for figures_above, tables_above in ((True, False), (True, True), (False, False), (False, True)):
        out: List[Tuple[str, Box, str, str]] = []
        for c in captions:
            box = _beside(c, captions, lines, graphics, page, figures_above if c[0] == FIGURE else tables_above)
            if box is not None and not any(_level(box, o[1]) > 0.5 and _across(box, o[1]) > 0.5 for o in out):
                out.append((c[0], box, c[3], c[1]))
        if len(out) > len(best):
            best = out
    return best


def _algorithms(page) -> List[Box]:
    """Boxes with steps of an algorithm: they are full of symbols and no equations."""
    out = []
    rules = [tuple(d["rect"]) for d in page.get_drawings() if d["rect"].height < 2 and d["rect"].width > 100]
    for block in page.get_text("blocks"):
        if block[6] == 0 and _ALGORITHM.match(block[4]):
            below = sorted(r[1] for r in rules if r[1] > block[3] - 3 and _across(r, tuple(block[:4])) > 0.5)
            out.append((block[0] - 5, block[1], block[2] + 5, below[1] if len(below) > 1 else below[0] if below else block[3]))
    return out


# ----------------------------------------------------------------------------- the page
def find_regions(page) -> List[Region]:
    """From top to bottom. A scanned page has no fonts and gives none."""
    lines = _lines(page)
    if not lines:
        return []
    pictures = _pictures(page, lines)
    found = [(kind, box, text, label, "", "") for kind, box, text, label in pictures]
    found += [(EQUATION, *equation) for equation in
              _equations(lines, page.rect.width, [p[1] for p in pictures] + [c[2] for c in _captions(page)] + _algorithms(page),
                         [tuple(d["rect"]) for d in page.get_drawings() if d["rect"].height < 2])]
    number, out = page.number + 1, []
    for kind, box, text, label, above, below in sorted(found, key=lambda f: (f[1][1], f[1][0])):
        out.append(Region(f"{kind}-{number}-{round(box[0])}-{round(box[1])}", kind, number, tuple(round(v, 1) for v in box), text[:2000], label, above, below))
    return out


def regions_of(path: Union[str, Path], page: int) -> List[Region]:
    """Of a page of a PDF, counted from 1; none if there is no such page."""
    with pymupdf.open(str(path)) as doc:
        return find_regions(doc[page - 1]) if 1 <= page <= len(doc) else []


def picture_of(path: Union[str, Path], region: Region, dpi: int = 200, margin: float = 6.0) -> bytes:
    """The region as a PNG."""
    with pymupdf.open(str(path)) as doc:
        page = doc[region.page - 1]
        x0, y0, x1, y1 = region.bbox
        clip = pymupdf.Rect(x0 - margin, y0 - margin, x1 + margin, y1 + margin) & page.rect
        return page.get_pixmap(dpi=dpi, clip=clip).tobytes("png")
