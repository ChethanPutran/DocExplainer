"""Every failure as one plain sentence that says what to do. The backend's own messages are not passed on: they can hold
paths, provider details or text of a document."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import httpx
from doc_explainer_sdk import DocExplainerError, ServerUnavailableError
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

UNEXPECTED = "The Doc Explainer MCP server could not handle this; try again, and check its output if it happens again."
MODEL_FAILED = ("Doc Explainer could not finish this because the language model failed or returned nothing usable; "
                "try again later, or check the model in Doc Explainer's settings.")

# What went wrong while a document was processed, or with a request, by the backend's stable error code.
_BY_CODE = {
    "unauthorized": "Doc Explainer refused the key; set DOC_EXPLAINER_API_KEY of the MCP server to the key the backend uses and restart it.",
    "document_not_found": "No document has this id; get the ids from list_documents, or see in list_jobs whether it is still being processed.",
    "job_not_found": "No processing job has this id; get the ids from list_jobs.",
    "session_not_found": "The question's temporary conversation was deleted while the answer was written; ask again.",
    "not_ready": "Doc Explainer is still starting; try again in a minute.",
    "queue_full": "Doc Explainer is busy with other documents; try again later.",
    "invalid_params": "Doc Explainer did not accept these values; check the ids with list_documents and get_outline.",
    "processing_failed": MODEL_FAILED,
    "protocol_error": "Something other than Doc Explainer answered; check DOC_EXPLAINER_URL of the MCP server.",
    "http_error": "Something other than Doc Explainer answered; check DOC_EXPLAINER_URL of the MCP server.",
    "internal_error": "Doc Explainer had an internal error; look in its log and try again.",
}

_JOB_FAILED = {
    "processing_failed": "The document could not be read or processed; open it in the Doc Explainer app to see why.",
    "unsupported_file_type": "Doc Explainer cannot read this type of file.",
    "not_ready": "The backend stopped while the document was processed; add it again in the app.",
}


def sentence_for(error: DocExplainerError) -> str:
    if error.code in _BY_CODE:
        return _BY_CODE[error.code]
    if isinstance(error, ServerUnavailableError):
        if isinstance(error.__cause__, httpx.TimeoutException):
            return "Doc Explainer did not answer in time; try again in a minute."
        return "Doc Explainer cannot be reached; start doc-explainer-server and check DOC_EXPLAINER_URL of the MCP server."
    return "Doc Explainer could not do this; look in its log and try again."


def job_failure(code: str) -> str:
    return _JOB_FAILED.get(code, "Processing this document failed; open it in the Doc Explainer app to see why.")


def bad_parameters(error: ValidationError) -> str:
    """Which parameter is wrong and why, without repeating its value."""
    parts = [f"{'.'.join(map(str, e['loc'])) or 'the call'} ({e['msg'][:1].lower()}{e['msg'][1:]})"
             for e in error.errors(include_input=False, include_url=False)]
    return f"Correct these parameters and call the tool again: {', '.join(parts)}."


@contextmanager
def plain_errors() -> Iterator[None]:
    """Failures of the backend, as errors a tool may show."""
    try:
        yield
    except DocExplainerError as e:
        raise ToolError(sentence_for(e)) from None
