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


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    token_f1: float
    grounding: float
    latency_ms: float


@dataclass(frozen=True)
class EvalReport:
    """Aggregated evaluation metrics across all cases."""

    run_name: str
    k: int
    case_count: int
    mean_recall_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    mean_token_f1: float
    mean_grounding: float
    p95_latency_ms: float
    case_scores: tuple[CaseScore, ...] = field(default_factory=tuple)

    def summary_dict(self) -> dict[str, float | int | str]:
        return {
            "run_name": self.run_name,
            "k": self.k,
            "case_count": self.case_count,
            "mean_recall_at_k": self.mean_recall_at_k,
            "mean_mrr": self.mean_mrr,
            "mean_ndcg_at_k": self.mean_ndcg_at_k,
            "mean_token_f1": self.mean_token_f1,
            "mean_grounding": self.mean_grounding,
            "p95_latency_ms": self.p95_latency_ms,
        }


@dataclass(frozen=True)
class RegressionDiff:
    """Comparison of candidate EvalReport against a baseline report."""

    baseline_name: str
    candidate_name: str
    deltas: dict[str, float]
    regressions: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return len(self.regressions) == 0
