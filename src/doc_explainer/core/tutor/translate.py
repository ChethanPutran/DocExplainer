"""A question in another language than the document, for the search: the embedding model finds nothing across languages (measured, see D04)."""
from __future__ import annotations

import logging
from typing import Iterable, Optional, Set

from ..common.language import is_foreign, vocabulary
from ..common.ports import JsonLLM
from ..common.structure import DocumentStructure, NodeKind
from . import prompts

logger = logging.getLogger(__name__)

SAMPLE_CHARS = 300


def vocabulary_of(structures: Iterable[DocumentStructure]) -> Set[str]:
    return vocabulary(n.text for s in structures for n in s.nodes if n.kind is not NodeKind.SENTENCE)


def for_search(llm: JsonLLM, question: str, before: str, known: Set[str], title: str, sample: str) -> Optional[str]:
    """The question in the language of the document; None when it is in this language already, or when the translation failed: then the
    question is searched as it is, and there is an answer all the same."""
    if not is_foreign(question, known):
        return None
    try:
        found = llm.ask_json(*prompts.translate_prompt(question, before, title, " ".join(sample.split())[:SAMPLE_CHARS])).get("search")
    except Exception as e:  # noqa: BLE001 - whatever it is, the question itself can still be answered
        logger.warning("Could not translate a question for the search: %s", type(e).__name__)
        return None
    return " ".join(found.split())[:1000] or None if isinstance(found, str) else None
