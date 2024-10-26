"""Data models for evaluation cases, predictions, and aggregated benchmark reports."""

from __future__ import annotations

from dataclasses import dataclass, field


class EvalError(ValueError):
    """Raised on malformed evaluation datasets or invalid metric parameters."""


@dataclass(frozen=True)
class EvalCase:
    """Single labeled RAG test case."""

    case_id: str
    query: str
    relevant_doc_ids: tuple[str, ...]
    reference_answer: str
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise EvalError("case_id cannot be empty")
