"""Benchmark evaluation runner over labeled datasets and predictions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from .metrics import context_grounding, mrr, ndcg_at_k, recall_at_k, token_f1
from .models import CaseScore, EvalCase, EvalError, EvalPrediction, EvalReport


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return ordered[rank]


class EvalRunner:
    """Score predictions or live system callbacks against an EvalCase dataset."""

    def __init__(self, k: int = 5) -> None:
        if k <= 0:
            raise EvalError("k must be positive")
        self.k = k

    def evaluate_predictions(
        self,
        cases: Sequence[EvalCase],
        predictions: Sequence[EvalPrediction],
        run_name: str = "eval",
    ) -> EvalReport:
        if not cases:
            raise EvalError("cases cannot be empty")
        pred_map = {p.case_id: p for p in predictions}
        scores: list[CaseScore] = []
        for case in cases:
            if case.case_id not in pred_map:
                raise EvalError(f"Missing prediction for case '{case.case_id}'")
            pred = pred_map[case.case_id]
            scores.append(
                CaseScore(
                    case_id=case.case_id,
                    recall_at_k=recall_at_k(pred.retrieved_doc_ids, case.relevant_doc_ids, self.k),
                    mrr=mrr(pred.retrieved_doc_ids, case.relevant_doc_ids),
                    ndcg_at_k=ndcg_at_k(pred.retrieved_doc_ids, case.relevant_doc_ids, self.k),
                    token_f1=token_f1(pred.generated_answer, case.reference_answer),
                    grounding=context_grounding(pred.generated_answer, pred.retrieved_contexts),
                    latency_ms=pred.latency_ms,
                )
            )
        n = len(scores)
        return EvalReport(
            run_name=run_name,
            k=self.k,
            case_count=n,
            mean_recall_at_k=round(sum(s.recall_at_k for s in scores) / n, 4),
            mean_mrr=round(sum(s.mrr for s in scores) / n, 4),
            mean_ndcg_at_k=round(sum(s.ndcg_at_k for s in scores) / n, 4),
            mean_token_f1=round(sum(s.token_f1 for s in scores) / n, 4),
            mean_grounding=round(sum(s.grounding for s in scores) / n, 4),
            p95_latency_ms=round(percentile([s.latency_ms for s in scores], 95.0), 2),
            case_scores=tuple(scores),
        )

    def run_callback(
        self,
        cases: Sequence[EvalCase],
        predict_fn: Callable[[EvalCase], EvalPrediction],
        run_name: str = "eval",
    ) -> EvalReport:
        preds = [predict_fn(c) for c in cases]
        return self.evaluate_predictions(cases, preds, run_name=run_name)
