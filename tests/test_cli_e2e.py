import json
import subprocess
import sys
from pathlib import Path

from rag_eval_bench.cli import main
from rag_eval_bench.datasets import save_eval_cases
from rag_eval_bench.models import EvalCase


def test_cli_eval_json(tmp_path: Path, capsys) -> None:
    cases_path = tmp_path / "cases.jsonl"
    preds_path = tmp_path / "preds.json"
    save_eval_cases([EvalCase("c1", "What is BM25?", ("d1",), "Sparse scoring")], cases_path)
    preds_path.write_text(json.dumps([{
        "case_id": "c1",
        "retrieved_doc_ids": ["d1"],
        "retrieved_contexts": ["BM25 sparse scoring algorithm"],
        "generated_answer": "Sparse scoring",
        "latency_ms": 12.0,
    }]))
    assert main(["--cases", str(cases_path), "--predictions", str(preds_path), "--k", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mean_recall_at_k"] == 1.0


