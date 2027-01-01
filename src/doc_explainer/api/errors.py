"""Errors raised by the service layer; REST and RPC each translate them into their own wire format."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorSpec:
    http_status: int
    rpc_code: int


# One table: every stable error code the API can return, with its REST status and JSON-RPC code.
ERRORS = {
    "invalid_params":         ErrorSpec(422, -32602),
    "unauthorized":           ErrorSpec(401, -32001),
    "processing_failed":      ErrorSpec(422, -32002),
    "not_ready":              ErrorSpec(503, -32003),
    "document_not_found":     ErrorSpec(404, -32004),
    "file_too_large":         ErrorSpec(413, -32005),
    "unsupported_file_type":  ErrorSpec(415, -32006),
    "internal_error":         ErrorSpec(500, -32603),
    "job_not_found":          ErrorSpec(404, -32008),
    "queue_full":             ErrorSpec(429, -32009),
    "question_not_found":     ErrorSpec(404, -32010),
    "concept_not_found":      ErrorSpec(404, -32011),
    "session_not_found":      ErrorSpec(404, -32012),
    "note_not_found":         ErrorSpec(404, -32013),
    "job_not_active":         ErrorSpec(409, -32014),
    "nothing_to_summarize":   ErrorSpec(409, -32015),
    "empty_summary":          ErrorSpec(422, -32016),
    "paper_not_found":        ErrorSpec(404, -32017),
    "collection_not_found":   ErrorSpec(404, -32018),
    "dependency_not_found":   ErrorSpec(404, -32019),
    "dependency_cycle":       ErrorSpec(409, -32020),
    "paper_exists":           ErrorSpec(409, -32021),
    "lab_unavailable":        ErrorSpec(503, -32022),
    "lab_unsupported":        ErrorSpec(501, -32023),
    "lab_failed":             ErrorSpec(502, -32024),
    "spec_not_found":         ErrorSpec(404, -32025),
    "lab_model_not_found":    ErrorSpec(404, -32026),
    "lab_experiment_not_found": ErrorSpec(404, -32027),
    "nothing_to_search":      ErrorSpec(409, -32028),
    "region_not_found":       ErrorSpec(404, -32029),
    "file_missing":           ErrorSpec(409, -32030),
    "not_processed":          ErrorSpec(409, -32031),
    "comparison_not_found":   ErrorSpec(404, -32032),
    "review_not_found":       ErrorSpec(404, -32033),
    "review_has_text":        ErrorSpec(409, -32034),
    "guess_first":            ErrorSpec(409, -32035),
    "paper_not_opened":       ErrorSpec(409, -32036),
    "news_not_found":         ErrorSpec(404, -32037),
    "news_not_due":           ErrorSpec(409, -32038),
    "speech_unavailable":     ErrorSpec(503, -32039),
    "model_not_connected":    ErrorSpec(409, -32040),
}


class ServiceError(Exception):
    """A failure the client should be told about, with a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str):
        if code not in ERRORS:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(message)
        self.code = code
        self.message = message

    @property
    def http_status(self) -> int:
        return ERRORS[self.code].http_status

    @property
    def rpc_code(self) -> int:
        return ERRORS[self.code].rpc_code
