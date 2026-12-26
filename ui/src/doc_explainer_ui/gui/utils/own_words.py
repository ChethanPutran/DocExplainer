"""The reader's highlights and notes on the pages of a few documents, for a request the reader asked to use them in."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Iterable, List, Tuple

logger = logging.getLogger(__name__)
MOST, LONGEST = 500, 5000


def own_words(documents: Iterable[Tuple[str, str]], file_of: Callable[[str], Path]) -> List[dict]:
    """``documents``: (doc_id, its file on this computer); ``file_of``: where the highlights of a file are. What cannot be read is left out, and nothing is
    changed: the viewer tells the reader about a damaged file. For worker threads."""
    out = []
    for doc_id, path in documents:
        try:
            items = json.loads(file_of(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as e:
            logger.warning("The highlights of a document could not be used: %s", type(e).__name__)
            continue
        for item in items if isinstance(items, list) else ():
            if not isinstance(item, dict):
                continue
            chosen = not (item.get("bookmark") or item.get("point"))            # else the text is only what stands near the place
            text = " ".join(str(item.get("text") or "").split())[:LONGEST] if chosen else ""
            note, page = " ".join(str(item.get("note") or "").split())[:LONGEST], item.get("page")
            if text or note:
                out.append({"doc_id": doc_id, "text": text, "note": note, "page": page + 1 if isinstance(page, int) and page >= 0 else 0})
    return out[:MOST]
