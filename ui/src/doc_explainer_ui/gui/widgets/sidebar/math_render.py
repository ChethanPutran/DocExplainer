"""LaTeX in a reply -> typeset equations in the chat bubble (and readable words for the voice).

Each equation is drawn by matplotlib's mathtext (no TeX installation, no network) and embedded in the bubble's rich
text as a picture. What mathtext cannot draw stays visible as its LaTeX source, never lost.
"""
from __future__ import annotations

import base64
import html
import io
import logging
import re
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

from PySide6.QtGui import QTextDocument

logger = logging.getLogger(__name__)

_MATH = re.compile(
    r"(?P<code>```.*?```|`[^`\n]*`)"                                       # never look inside code
    r"|\$\$(?P<d1>.+?)\$\$|\\\[(?P<d2>.+?)\\\]"                           # display
    r"|\\begin\{(?P<env>equation|align|aligned|gather)\*?\}(?P<d3>.+?)\\end\{(?P=env)\*?\}"
    r"|\\\((?P<i1>.+?)\\\)"                                                # inline
    r"|(?<![\\$\w])\$(?=[^\s$])(?P<i2>(?:\\.|[^$\\\n])+?)(?<=[^\s\\])\$(?![\d$])",     # $x$, but not "$5 and $10"
    re.S)
_REPLACE = [(r"\\[dt]frac", r"\\frac"), (r"\\text(?:rm|it)?\b", r"\\mathrm"), (r"\\operatorname\*?", r"\\mathrm"),
            (r"\\(?:boldsymbol|bm)\b", r"\\mathbf"), (r"\\(?:big|Big|bigg|Bigg)[lr]?(?![a-zA-Z])", ""),
            (r"\\(?:label|tag)\{[^}]*\}", ""), (r"\\(?:nonumber|displaystyle|limits)\b", ""),
            (r"\\le(?![a-zA-Z])", r"\\leq"), (r"\\ge(?![a-zA-Z])", r"\\geq")]
_MAX_WIDTH = 320            # logical pixels: the sidebar is narrow
_SCALE = 2                  # drawn at twice the size, shown at half: sharp on dense screens


@lru_cache(maxsize=512)
def _picture(tex: str, size: float, colour: str) -> Optional[Tuple[str, int, int]]:
    """``(data URI, width, height)``, or None if this cannot be typeset."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser

    try:
        source = f"${tex}$"
        dpi = 96 * _SCALE
        font = FontProperties(size=size)
        width, height, depth, *_ = MathTextParser("path").parse(source, dpi=72, prop=font)
        figure = Figure(figsize=((width + 2) / 72, (height + 2) / 72))
        FigureCanvasAgg(figure)
        figure.text(1 / (width + 2), (depth + 1) / (height + 2), source, fontproperties=font, color=colour)
        out = io.BytesIO()
        figure.savefig(out, format="png", dpi=dpi, transparent=True)
        data = out.getvalue()
        pixels_w, pixels_h = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        return ("data:image/png;base64," + base64.b64encode(data).decode("ascii"),
                max(1, pixels_w // _SCALE), max(1, pixels_h // _SCALE))
    except Exception as e:  # noqa: BLE001 - an unsupported command must never break the chat
        logger.debug("Cannot typeset %r: %s", tex, e)
        return None


def _rows(tex: str) -> List[str]:
    """Multi-line environments are drawn one row at a time (mathtext has no alignment)."""
    tex = re.sub(r"\\(begin|end)\{(aligned|align|split|gathered|equation)\*?\}", "", tex)
    if re.search(r"\\begin\{", tex):               # matrices, cases: not drawable
        return [tex]
    return [r.replace("&", "").strip() for r in re.split(r"\\\\", tex) if r.strip()]


def _equation(tex: str, display: bool, size: float, colour: str) -> str:
    joined = typeset(tex, size, colour, display)
    if joined is None:
        return f"<code>{html.escape(tex.strip())}</code>"
    return f'<br><span>&nbsp;&nbsp;&nbsp;{joined}</span><br>' if display else joined


def typeset(tex: str, size: float = 10.0, colour: str = "#000000", display: bool = False) -> Optional[str]:
    """HTML with the equation as pictures, one for each line of a display; None if it cannot be typeset."""
    drawn = []
    for row in _rows(tex) if display else [tex]:
        clean = " ".join(row.split())
        for pattern, repl in _REPLACE:
            clean = re.sub(pattern, repl, clean)
        picture = _picture(clean, size + (1 if display else 0), colour)
        if picture is None:
            return None
        uri, width, height = picture
        if width > _MAX_WIDTH:
            width, height = _MAX_WIDTH, max(1, height * _MAX_WIDTH // width)
        drawn.append(f'<img src="{uri}" width="{width}" height="{height}" style="vertical-align: middle;">')
    return "<br>".join(drawn) or None


def mark_links(text: str, places: Sequence[int]) -> str:
    """``text`` with an invisible mark where link 0, 1, ... goes. Never inside an equation or a code block: behind it."""
    blocks = [m.span() for m in _MATH.finditer(text)]
    where = [next((end for start, end in blocks if start < at < end), min(max(at, 0), len(text))) for at in places]
    for i in sorted(range(len(where)), key=lambda i: (where[i], i), reverse=True):
        text = f"{text[:where[i]]}\u2064{i}\u2064{text[where[i]:]}"
    return text


def rich_text(markdown: str, size: float = 10.0, colour: str = "#000000", links: Sequence[str] = ()) -> Optional[str]:
    """HTML for a markdown reply that contains equations or links (``mark_links``); None if it has none (show the markdown as it
    is). ``links``: the HTML of each."""
    found: List[Tuple[str, bool]] = []

    def take(m: re.Match) -> str:
        if m.group("code"):
            return m.group("code")
        display = next((m.group(g) for g in ("d1", "d2", "d3") if m.group(g) is not None), None)
        found.append((display, True) if display is not None else (m.group("i1") or m.group("i2"), False))
        return f"\x02{len(found) - 1}\x02".replace("\x02", "\u2063")       # invisible marks survive markdown

    text = _MATH.sub(take, markdown)
    if not found and not links:
        return None
    document = QTextDocument()
    document.setMarkdown(text)
    page = re.sub("\u2064(\\d+)\u2064", lambda m: links[int(m.group(1))] if int(m.group(1)) < len(links) else "", document.toHtml())
    return re.sub("\u2063(\\d+)\u2063", lambda m: _equation(*found[int(m.group(1))], size, colour), page)


def note_text(text: str, size: float = 10.0, colour: str = "#000000") -> str:
    """HTML for what the reader typed: shown as it is, with its line breaks. Only equations are typeset."""
    def plain(part: str) -> str:
        return html.escape(part).replace("\n", "<br>")

    out, end = [], 0
    for m in _MATH.finditer(text):
        display = next((m.group(g) for g in ("d1", "d2", "d3") if m.group(g) is not None), None)
        inline = m.group("i1") or m.group("i2")
        out.append(plain(text[end:m.start()]))
        out.append(plain(m.group()) if m.group("code") else _equation(display or inline, display is not None, size, colour))
        end = m.end()
    return "".join(out) + plain(text[end:])


_WORDS = [(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r" \1 over \2 "), (r"\\sqrt\{([^{}]*)\}", r" square root of \1 "),
          (r"\^\{?2\}?(?![\d])", " squared "), (r"\^\{([^{}]*)\}|\^(\w)", r" to the power \1\2 "),
          (r"_\{([^{}]*)\}|_(\w)", r" \1\2 "), (r"\\sum", " the sum of "), (r"\\int", " the integral of "),
          (r"\\times|\\cdot", " times "), (r"\\leq?(?![a-z])", " at most "), (r"\\geq?(?![a-z])", " at least "),
          (r"\\approx", " approximately "), (r"\\(?:to|rightarrow)", " to "), (r"=", " equals "),
          (r"\\(?:mathrm|mathbf|mathcal|mathbb|text|left|right|hat|bar|vec)", " "), (r"\\([a-zA-Z]+)", r" \1 "),
          (r"[{}&\\]", " ")]


def spoken_math(text: str) -> str:
    """Replace each equation by roughly what a person would say."""
    def say(m: re.Match) -> str:
        if m.group("code"):
            return m.group("code")
        tex = next(m.group(g) for g in ("d1", "d2", "d3", "i1", "i2") if m.group(g) is not None)
        for pattern, repl in _WORDS:
            tex = re.sub(pattern, repl, tex)
        return f" {' '.join(tex.split())} "

    return _MATH.sub(say, text)
