"""The diagram that comes with a reply: a ```` ```visual ```` block of JSON, drawn here with matplotlib.

The model only DESCRIBES the picture (boxes and arrows, or numbers); nothing it writes is ever executed.

    {"type": "flow", "title": "...", "nodes": [{"id": "a", "label": "..."}], "edges": [{"from": "a", "to": "b", "label": ""}]}
    {"type": "bar",  "title": "...", "labels": [...], "values": [...], "unit": ""}
    {"type": "line", "title": "...", "x": [...], "series": [{"name": "...", "y": [...]}], "xlabel": "", "ylabel": ""}
"""
from __future__ import annotations

import io
import json
import logging
import re
import textwrap
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

_BLOCK = re.compile(r"```visual\s*\n?(.*?)(```|\Z)", re.S)
MAX_NODES, MAX_POINTS, MAX_SERIES = 20, 40, 5


def split_visual(text: str) -> Tuple[str, Optional[str], bool]:
    """``(prose, diagram source or None, is the block complete)``."""
    match = _BLOCK.search(text)
    if not match:
        return text, None, True
    prose = (text[:match.start()].rstrip() + "\n\n" + text[match.end():].lstrip()).strip()
    return prose, match.group(1).strip(), match.group(2) == "```"


def render(source: str) -> Optional[bytes]:
    """PNG of the diagram, or None if the description makes no sense."""
    try:
        spec = json.loads(source)
        draw = {"flow": _flow, "bar": _bar, "line": _line}[spec["type"]]
        figure = draw(spec)
        if spec.get("title"):
            figure.axes[0].set_title(textwrap.fill(_plain(spec["title"]), 40), fontsize=10)
        out = io.BytesIO()
        figure.savefig(out, format="png", dpi=110, bbox_inches="tight", facecolor="white")
        return out.getvalue()
    except Exception as e:  # noqa: BLE001 - a bad diagram must never break the chat
        logger.warning("Could not draw the diagram: %s", e)
        return None


def _figure(width: float, height: float):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width, height))
    FigureCanvasAgg(figure)
    return figure, figure.add_subplot()


def _plain(value) -> str:
    return str(value)[:120].replace("$", "\\$")        # labels are text, not mathtext


def _flow(spec: dict):
    nodes = {str(n["id"]): _plain(n.get("label") or n["id"]) for n in spec["nodes"][:MAX_NODES]}
    edges = [(str(e["from"]), str(e["to"]), _plain(e.get("label", ""))) for e in spec.get("edges", [])]
    edges = [e for e in edges if e[0] in nodes and e[1] in nodes and e[0] != e[1]]
    if not nodes:
        raise ValueError("no boxes")
    level = dict.fromkeys(nodes, 0)                     # rows: each box below everything that points to it
    for _ in range(len(nodes)):                         # bounded, so a loop in the diagram cannot run for ever
        for a, b, _label in edges:
            if level[b] <= level[a] < len(nodes) - 1:
                level[b] = level[a] + 1
    rows = [[n for n in nodes if level[n] == r] for r in sorted(set(level.values()))]
    widest = max(len(r) for r in rows)
    figure, ax = _figure(max(3.4, 1.7 * widest), 0.95 * len(rows) + 0.3)
    at = {n: ((i + 0.5) / len(row), -r) for r, row in enumerate(rows) for i, n in enumerate(row)}
    wrap = max(12, 30 // widest)
    boxes = {n: ax.text(*at[n], textwrap.fill(label, wrap), ha="center", va="center", fontsize=8.5, zorder=3,
                        bbox={"boxstyle": "round,pad=0.5", "fc": "#e8f0fe", "ec": "#4a6fb5"})
             for n, label in nodes.items()}
    ax.set_xlim(0, 1)
    ax.set_ylim(-len(rows) + 0.5, 0.5)
    figure.canvas.draw()                                # the boxes have a size only once drawn
    renderer, to_data = figure.canvas.get_renderer(), ax.transData.inverted()
    half = {}                                           # half width and height of each box, in data units
    for n, text in boxes.items():
        (x0, y0), (x1, y1) = to_data.transform(text.get_bbox_patch().get_window_extent(renderer).get_points())
        half[n] = ((x1 - x0) / 2, (y1 - y0) / 2)

    def edge_of(n, towards):                            # where the line from this box's middle leaves the box
        (x, y), (tx, ty), (w, h) = at[n], towards, half[n]
        dx, dy = tx - x, ty - y
        t = min(w / abs(dx) if dx else 9e9, h / abs(dy) if dy else 9e9, 0.5)
        return x + dx * t, y + dy * t

    for a, b, label in edges:
        ax.annotate("", xy=edge_of(b, at[a]), xytext=edge_of(a, at[b]), zorder=4,
                    arrowprops={"arrowstyle": "-|>", "color": "#555", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 11})
        if label:
            ax.text((at[a][0] + at[b][0]) / 2, (at[a][1] + at[b][1]) / 2, label, fontsize=7.5, color="#444",
                    ha="center", va="center", zorder=5, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.axis("off")
    return figure


def _bar(spec: dict):
    labels = [textwrap.fill(_plain(x), 18) for x in spec["labels"][:MAX_POINTS]]
    values = [float(v) for v in spec["values"][:MAX_POINTS]]
    if not values or len(values) != len(labels):
        raise ValueError("labels and values do not match")
    figure, ax = _figure(3.6, 0.4 * len(values) + 0.9)
    bars = ax.barh(range(len(values)), values, color="#4a6fb5")
    ax.set_yticks(range(len(values)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.bar_label(bars, fontsize=8, padding=2)
    ax.margins(x=0.18)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel(_plain(spec.get("unit", "")), fontsize=8)
    return figure


def _line(spec: dict):
    x = spec["x"][:MAX_POINTS]
    series = spec["series"][:MAX_SERIES]
    if not x or not series:
        raise ValueError("nothing to plot")
    figure, ax = _figure(3.8, 2.8)
    for s in series:
        ax.plot(x, [float(v) for v in s["y"][:MAX_POINTS]], marker="o", markersize=3, label=_plain(s.get("name", "")))
    ax.set_xlabel(_plain(spec.get("xlabel", "")), fontsize=8)
    ax.set_ylabel(_plain(spec.get("ylabel", "")), fontsize=8)
    ax.tick_params(labelsize=8)
    if any(s.get("name") for s in series):
        ax.legend(fontsize=8)
    return figure
