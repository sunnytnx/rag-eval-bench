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


@dataclass(frozen=True)
class EvalPrediction:
    """Observed retrieval and generation output for an EvalCase."""

    case_id: str
    retrieved_doc_ids: tuple[str, ...]
    retrieved_contexts: tuple[str, ...]
    generated_answer: str
    latency_ms: float = 0.0
