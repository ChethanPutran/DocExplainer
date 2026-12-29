"""How many pages of a PDF are only a picture (no text layer): those are the pages OCR reads. Counted on this computer, before anything
is sent, so the reader can be asked before the vision model reads them (D27, Y3). The same rule as the service's PDF parser."""
from __future__ import annotations

from typing import Tuple


def scanned_pages(path: str) -> Tuple[int, int]:
    """(scanned pages, all pages); (0, 0) for what is not a readable PDF."""
    if not str(path).lower().endswith(".pdf"):
        return 0, 0
    try:
        import pymupdf
        with pymupdf.open(str(path)) as doc:
            scanned = sum(1 for page in doc if not page.get_text("text").strip() and page.get_images())
            return scanned, len(doc)
    except Exception:  # noqa: BLE001 - a broken file is the service's to report
        return 0, 0
