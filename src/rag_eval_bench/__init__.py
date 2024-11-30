"""Public API for rag_eval_bench."""

from .datasets import load_eval_cases, save_eval_cases
from .metrics import (
    context_grounding,
    exact_match,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    token_f1,
)
from .models import EvalCase, EvalError, EvalPrediction, EvalReport, RegressionDiff
from .reporters import compare_baselines, render_markdown_report
from .runner import EvalRunner
from .slicing import evaluate_by_tag

__all__ = [
    "EvalCase",
    "EvalError",
    "EvalPrediction",
    "EvalReport",
    "EvalRunner",
    "RegressionDiff",
    "compare_baselines",
    "context_grounding",
    "evaluate_by_tag",
    "exact_match",
    "load_eval_cases",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "render_markdown_report",
    "save_eval_cases",
    "token_f1",
]
