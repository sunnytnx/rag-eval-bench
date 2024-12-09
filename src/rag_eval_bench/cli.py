"""CLI for running RAG benchmark reports from JSONL datasets and predictions."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .datasets import load_eval_cases
from .models import EvalPrediction
from .reporters import render_markdown_report
from .runner import EvalRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-eval-bench")
    parser.add_argument("--cases", required=True, help="JSONL file of EvalCase entries")
    parser.add_argument("--predictions", required=True, help="JSON file of predictions")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    cases = load_eval_cases(args.cases)
    raw_preds = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    preds = [
        EvalPrediction(
            case_id=p["case_id"],
            retrieved_doc_ids=tuple(p["retrieved_doc_ids"]),
            retrieved_contexts=tuple(p.get("retrieved_contexts", [])),
            generated_answer=p["generated_answer"],
            latency_ms=float(p.get("latency_ms", 0.0)),
        )
        for p in raw_preds
    ]
    report = EvalRunner(k=args.k).evaluate_predictions(cases, preds, run_name="cli-eval")
    if args.format == "markdown":
        print(render_markdown_report(report))
    else:
        print(json.dumps(report.summary_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
