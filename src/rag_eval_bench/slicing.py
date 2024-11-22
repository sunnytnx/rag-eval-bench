"""Tag-based stratified slice metrics for diagnosing per-category failures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from .models import EvalCase, EvalPrediction, EvalReport
from .runner import EvalRunner


def evaluate_by_tag(
    cases: Sequence[EvalCase],
    predictions: Sequence[EvalPrediction],
    k: int = 5,
) -> dict[str, EvalReport]:
    """Compute separate EvalReport summaries grouped by case tag."""
    grouped: dict[str, list[EvalCase]] = defaultdict(list)
    for case in cases:
        tags = case.tags or ("untagged",)
        for tag in tags:
            grouped[tag].append(case)
    runner = EvalRunner(k=k)
    return {
        tag: runner.evaluate_predictions(tag_cases, predictions, run_name=f"tag:{tag}")
        for tag, tag_cases in sorted(grouped.items())
    }
