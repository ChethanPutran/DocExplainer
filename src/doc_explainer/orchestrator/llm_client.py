"""Adapts an LLM wrapper to the ``JsonLLM`` and ``TextLLM`` ports.

Rate limiting and retry-after handling stay in the wrapper. What this adds: when an answer comes back empty or
cut off (a reasoning model that spent its budget thinking), it asks again with a BIGGER output budget, up to the
configured cap, instead of repeating the same request.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Iterator, Optional

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate

from ..core.common.ports import LLMError, LLMFormatError
from ..core.llm.base import BaseLLM
from ..core.usage import UsageLedger
from .metering import Meter

logger = logging.getLogger(__name__)
_TEMPLATE = "{system}\n\n{user}"


def _is_format_error(e: BaseException) -> bool:
    """A parser failure, however deeply the wrapper wrapped it (BaseLLM.generate re-raises as RuntimeError)."""
    while e is not None:
        if isinstance(e, OutputParserException):
            return True
        e = e.__cause__ or e.__context__
    return False


def _text_of(chunk: Any) -> str:
    piece = getattr(chunk, "content", chunk)
    if isinstance(piece, str):
        return piece
    if isinstance(piece, list):  # content blocks: keep the text ones, never the model's reasoning
        return "".join(b.get("text", "") if isinstance(b, dict) and b.get("type") in (None, "text") else (b if isinstance(b, str) else "")
                       for b in piece)
    return ""


class LLMJsonClient:
    def __init__(self, llm: BaseLLM, vision: Optional[BaseLLM] = None, usage: Optional[UsageLedger] = None):
        self._lock, self._usage = threading.Lock(), usage
        self.use(llm, vision)

    def use(self, llm: BaseLLM, vision: Optional[BaseLLM] = None) -> None:
        """Switch models; everything holding this client uses them from the next request on.

        ``vision`` answers requests that carry a picture (None: ``llm`` does that too)."""
        # one generic template for every task: the task is described in the text, so a single wrapper can be shared
        llm.set_prompt_template(PromptTemplate.from_template(_TEMPLATE), json_output=True)
        if vision is not None:
            vision._limiter = getattr(llm, "_limiter", None) or vision._limiter     # one account, one rate limit
        with self._lock:
            self.llm, self.vision, self._variants = llm, vision, {}

    def _for_budget(self, budget, base=None):
        """The wrapper for one output budget (the configured one is ``base`` itself)."""
        base = base or self.llm
        if budget is None or budget == base.max_tokens:
            return base
        with self._lock:
            variant = self._variants.get((id(base), budget))
            if variant is None:
                variant = self._variants[id(base), budget] = base.with_max_tokens(budget)
                variant.set_prompt_template(PromptTemplate.from_template(_TEMPLATE), json_output=True)
        return variant

    def _metered(self, llm: BaseLLM) -> tuple:
        """(what notes the usage of the next call, the arguments that connect it); nothing without a ledger."""
        if self._usage is None:
            return None, {}
        meter = Meter(self._usage, llm)
        return meter, {"config": {"callbacks": [meter]}}

    def ask_json(self, system: str, user: str) -> Dict[str, Any]:
        budgets = self.llm.token_budgets()
        last: Exception = LLMFormatError("The model did not return valid JSON.")
        for i, budget in enumerate(budgets):
            try:
                llm = self._for_budget(budget)
                result = llm.generate({"system": system, "user": user}, **self._metered(llm)[1])
            except Exception as e:
                if not _is_format_error(e):
                    raise LLMError(f"{type(e).__name__}: {str(e)[:300]}") from e
                last = LLMFormatError(f"The model did not return valid JSON (output budget {budget}): {str(e)[:200]}")
                if i + 1 < len(budgets):
                    logger.warning("Empty or invalid JSON with max_tokens=%s; retrying with max_tokens=%s", budget, budgets[i + 1])
                continue
            if not isinstance(result, dict):
                raise LLMFormatError(f"Expected a JSON object, got {type(result).__name__}")
            return result
        raise last

    def stream_text(self, system: str, user: str, image: Optional[str] = None) -> Iterator[str]:
        """The reply as it is written. An empty reply is retried with a bigger budget before any text was shown.

        ``image``: a PNG in base64 that goes with the request; it is answered by the vision model."""
        base = (image and self.vision) or self.llm
        request: Any = _TEMPLATE.format(system=system, user=user)
        if image:
            request = [HumanMessage(content=[{"type": "text", "text": request},
                                             {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}])]
        budgets = base.token_budgets()
        for i, budget in enumerate(budgets):
            llm = self._for_budget(budget, base)
            llm._wait_for_rate_limit()
            produced, written, (meter, metered) = False, [], self._metered(llm)
            try:
                for chunk in llm.get_model().stream(request, **metered):
                    piece = _text_of(chunk)
                    if piece:
                        produced = True
                        written.append(piece)
                        yield piece
            except ValueError as e:
                if produced or "No generation chunks" not in str(e):   # (langchain's way of saying: nothing was written)
                    raise LLMError(f"{type(e).__name__}: {str(e)[:300]}") from e
            except Exception as e:
                if produced:
                    raise LLMError(f"The reply was cut off: {type(e).__name__}: {str(e)[:200]}") from e
                raise LLMError(f"{type(e).__name__}: {str(e)[:300]}") from e
            finally:
                llm._last_request_at = time.monotonic()
                if meter and produced:
                    meter.guess(system + user, "".join(written))         # (does nothing when the provider told)
            if produced:
                return
            if i + 1 < len(budgets):
                logger.warning("Empty reply with max_tokens=%s; retrying with max_tokens=%s", budget, budgets[i + 1])
        raise LLMFormatError("The model returned an empty reply.")
