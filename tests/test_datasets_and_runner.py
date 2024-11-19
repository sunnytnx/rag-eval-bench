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


