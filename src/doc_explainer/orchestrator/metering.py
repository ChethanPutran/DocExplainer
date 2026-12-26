"""Reads what a request to the model used and cost, and puts it in the ledger."""
from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

from langchain_core.callbacks import BaseCallbackHandler

from ..core.usage import UsageLedger, current_charge

logger = logging.getLogger(__name__)
_CHARS_PER_TOKEN = 4


def _figures(response: Any) -> Tuple[int, int, Optional[float]]:
    """(tokens in, tokens out, US dollars or None) of a langchain ``LLMResult``."""
    reported = (response.llm_output or {}).get("token_usage") or {}
    message = next((getattr(g, "message", None) for generations in response.generations for g in generations), None)
    meta = getattr(message, "response_metadata", None) or {}
    if meta.get("reported_usage"):                      # a stream (see AIRouterWrapper): the last one is the complete one
        reported = meta["reported_usage"][-1]
    tokens = getattr(message, "usage_metadata", None) or {}
    cost = next((v for v in (reported.get("total_cost"), reported.get("cost"), meta.get("cost")) if isinstance(v, (int, float))), None)
    return (int(reported.get("prompt_tokens") or tokens.get("input_tokens") or 0),       # (langchain adds up figures that a stream repeats)
            int(reported.get("completion_tokens") or tokens.get("output_tokens") or 0), cost)


class Meter(BaseCallbackHandler):
    """For one call of a wrapper. Each reply is recorded, also those that are thrown away and asked for again: they were paid for."""

    def __init__(self, ledger: UsageLedger, llm: Any):
        self._ledger, self._charge = ledger, current_charge()       # now: a stream may be ended from another place
        self._provider, self._model = getattr(llm, "provider", ""), getattr(llm, "model_name", "")
        self.recorded = False

    def on_llm_end(self, response: Any, **_: Any) -> None:
        tokens_in, tokens_out, cost = _figures(response)
        if tokens_in or tokens_out or cost is not None:
            self._record(tokens_in, tokens_out, cost)

    def guess(self, sent: str, received: str) -> None:
        """A stream that ended without figures: broken off, or a provider that does not send them."""
        if not self.recorded:
            self._record(len(sent) // _CHARS_PER_TOKEN, len(received) // _CHARS_PER_TOKEN, None)

    def _record(self, tokens_in: int, tokens_out: int, cost: Optional[float]) -> None:
        self.recorded = True
        try:
            self._ledger.record(self._charge, self._provider, self._model, tokens_in, tokens_out, cost)
        except Exception:  # noqa: BLE001 - the answer matters more than its price
            logger.exception("The usage of a model request could not be saved")
