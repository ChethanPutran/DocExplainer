"""Reading scanned pages: on this computer (RapidOCR) or by the vision model (D27 section 4, Y3).

``ScannedPages`` is the page reader the PDF parser is given. ``ocr.where`` says which one reads; online, each scanned page is ONE request to
the vision model (``llm.vision_model``), with the picture of the page and a prompt that asks for its text only. A failure is an error that says
why: the local engine never reads in its place, and a page is never quietly left empty.
"""
from __future__ import annotations

import base64
import logging
from typing import Any, Callable, List

from ..core.common.ports import JsonLLM
from ..core.document import ocr
from ..core.usage import charged_to, current_charge
from . import packs

logger = logging.getLogger(__name__)
SCALE = 2.0                      # 144 dpi: small print stays readable, the picture stays small
SYSTEM = ("You read the text of one scanned page, exactly as it is printed. Keep its language and spelling; do not translate, correct, "
          "summarise or explain. Leave out page numbers and running headers. Answer with JSON only.")
USER = ('Give the text of this page as {"paragraphs": ["first paragraph", "second paragraph", ...]}, in reading order (a column after the '
        'other). Join the lines of a paragraph with spaces; a heading is a paragraph of its own. A page without text: {"paragraphs": []}.')


class OcrError(RuntimeError):
    """A scanned page could not be read by the vision model; the message says why and what to do."""


def paragraphs_of(answer: Any) -> List[str]:
    try:
        found = answer["paragraphs"]
    except (KeyError, TypeError) as e:
        raise OcrError("The vision model did not give the text of a scanned page as asked.") from e
    if not isinstance(found, list):
        raise OcrError("The vision model did not give the text of a scanned page as a list of paragraphs.")
    return [" ".join(str(p).split()) for p in found if isinstance(p, str) and p.strip()]


def as_lines(paragraphs: List[str], width: float, height: float) -> List[List[ocr.Line]]:
    """Paragraphs placed down the page in their order: the parser needs places, and the model gives none."""
    step = height / (len(paragraphs) + 1)
    return [[((36.0, step * (i + 0.5), max(width - 36.0, 37.0), step * (i + 0.5) + 10.0), text)] for i, text in enumerate(paragraphs)]


class VisionPageReader:
    def __init__(self, llm: JsonLLM):
        self._llm = llm

    def __call__(self, page) -> List[List[ocr.Line]]:
        import pymupdf

        picture = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB).tobytes("png")
        charge = current_charge()
        try:
            with charged_to(charge.user_id, "ocr", charge.doc_id, charge.session_id):
                answer = self._llm.ask_json(SYSTEM, USER, image=base64.b64encode(picture).decode("ascii"))
        except Exception as e:  # noqa: BLE001 - said, never replaced by the local engine
            raise OcrError(f"The vision model could not read scanned page {page.number + 1} ({str(e)[:200]}). Check the network and the "
                           "vision model in Settings > Model, or read scanned pages on this computer (Settings > Learning).") from e
        return as_lines(paragraphs_of(answer), page.rect.width, page.rect.height)


def local_with_packs(page) -> List[List[ocr.Line]]:
    """RapidOCR on this computer; in the program without Python it may come as a pack downloaded while the service runs."""
    if not ocr.installed() and packs.activate():
        ocr.retry()
    return ocr.local_reader(page)


class ScannedPages:
    """The reader the parser holds; ``where`` can change while the service runs (the next scanned page is read the new way)."""

    def __init__(self, where: str, online: Callable[[Any], List[List[ocr.Line]]], local: Callable[[Any], List[List[ocr.Line]]] = local_with_packs):
        if where not in ("local", "online"):
            raise ValueError(f"ocr.where is {where!r}; use local or online")
        self.where, self._online, self._local = where, online, local

    def __call__(self, page) -> List[List[ocr.Line]]:
        return (self._online if self.where == "online" else self._local)(page)
