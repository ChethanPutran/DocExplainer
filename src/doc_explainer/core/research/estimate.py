"""How long a paper takes to read: length, difficulty, how closely it is read, and how fast this reader is."""
from __future__ import annotations

import re
from statistics import median
from typing import Sequence, Tuple

from .models import Depth, Paper

WORDS_PER_MINUTE = {Depth.QUICK: 450, Depth.NORMAL: 180, Depth.DEEP: 70}
WORDS_PER_PAGE = 450
USUAL_PAGES = 12                    # for a paper that was never opened
MIN_HISTORY, MAX_HISTORY = 3, 20    # finished papers needed before the reader's own speed counts, and how many are used

_MATH = re.compile(r"[=<>≤≥≈≠±×÷∑∏∫∂∇√∞∈∉⊂⊆∪∩∀∃→←↔⇒⇔∝‖⊗⊕·^_\u0370-\u03ff\U0001d400-\U0001d7ff]")
_CAPTION = re.compile(r"^\s*(?:figure|fig\.?|table)\s*\d+\s*[.:]", re.I | re.M)


def difficulty(text: str) -> float:
    """1.0 to 2.0. PDFs do not say what is an equation, so this counts mathematical signs and captions in the text."""
    words = len(text.split())
    if words < 50:
        return 1.0
    signs = len(_MATH.findall(text)) / words            # about 0.02 in prose, 0.3 in dense mathematics
    captions = len(_CAPTION.findall(text)) / words * 1000
    return round(1.0 + min(0.8, signs * 2.7) + min(0.2, captions * 0.05), 2)


def base_minutes(paper: Paper) -> float:
    """For an average reader."""
    words = paper.words or (paper.pages or USUAL_PAGES) * WORDS_PER_PAGE
    return words / WORDS_PER_MINUTE[paper.depth] * paper.difficulty


def is_rough(paper: Paper) -> bool:
    """True when the length is a guess."""
    return not (paper.words or paper.pages)


def personal_factor(finished: Sequence[Tuple[float, float]]) -> float:
    """How much longer (above 1) or shorter this reader takes: from (estimated, actual) minutes, newest first."""
    ratios = [actual / estimated for estimated, actual in finished[:MAX_HISTORY] if estimated > 0 and actual > 0]
    return min(2.5, max(0.4, median(ratios))) if len(ratios) >= MIN_HISTORY else 1.0
