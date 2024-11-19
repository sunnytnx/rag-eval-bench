from pathlib import Path

import pytest

from rag_eval_bench.datasets import load_eval_cases, save_eval_cases
from rag_eval_bench.models import EvalCase, EvalError, EvalPrediction
from rag_eval_bench.reporters import compare_baselines, render_markdown_report
from rag_eval_bench.runner import EvalRunner


def test_jsonl_dataset_roundtrip_and_malformed_guard(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    cases = [EvalCase("c1", "Query?", ("d1",), "Ans", tags=("rag",))]
    save_eval_cases(cases, path)
    loaded = load_eval_cases(path)
    assert loaded[0].case_id == "c1"

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not-json}\n")
    with pytest.raises(EvalError):
        load_eval_cases(bad)


def test_runner_and_regression_comparison() -> None:
    cases = [EvalCase("c1", "Q", ("d1",), "alpha beta")]
    good = [EvalPrediction("c1", ("d1",), ("alpha beta",), "alpha beta", 20.0)]
    worse = [EvalPrediction("c1", ("d9",), ("unrelated",), "gamma", 90.0)]
    runner = EvalRunner(k=1)
    r1 = runner.evaluate_predictions(cases, good, "base")
    r2 = runner.evaluate_predictions(cases, worse, "cand")
    diff = compare_baselines(r1, r2, max_drop=0.05)
    assert not diff.passed
    assert len(diff.regressions) >= 3
    md = render_markdown_report(r1)
    assert "| Recall@1 | 1.0000 |" in md
