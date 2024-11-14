"""Report formatting and baseline regression checking."""

from __future__ import annotations

import json
from pathlib import Path

from .models import EvalReport, RegressionDiff

_METRIC_KEYS = (
    "mean_recall_at_k",
    "mean_mrr",
    "mean_ndcg_at_k",
    "mean_token_f1",
    "mean_grounding",
)


def compare_baselines(
    baseline: EvalReport,
    candidate: EvalReport,
    max_drop: float = 0.02,
) -> RegressionDiff:
    """Detect metric drops exceeding max_drop between baseline and candidate."""
    b_dict = baseline.summary_dict()
    c_dict = candidate.summary_dict()
    deltas: dict[str, float] = {}
    regressions: list[str] = []
    for key in _METRIC_KEYS:
        delta = round(float(c_dict[key]) - float(b_dict[key]), 4)
        deltas[key] = delta
        if delta < -max_drop:
            regressions.append(f"{key} dropped by {abs(delta):.4f} (> {max_drop:.4f})")
    return RegressionDiff(
        baseline_name=baseline.run_name,
        candidate_name=candidate.run_name,
        deltas=deltas,
        regressions=tuple(regressions),
    )
