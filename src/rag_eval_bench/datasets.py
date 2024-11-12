"""Load and save JSONL RAG evaluation suites."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .models import EvalCase, EvalError


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            cases.append(
                EvalCase(
                    case_id=obj["case_id"],
                    query=obj["query"],
                    relevant_doc_ids=tuple(obj["relevant_doc_ids"]),
                    reference_answer=obj["reference_answer"],
                    tags=tuple(obj.get("tags", [])),
                )
            )
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise EvalError(f"Malformed JSONL eval case at line {line_no}: {exc}") from exc
    return cases


def save_eval_cases(cases: Sequence[EvalCase], path: str | Path) -> None:
    lines = [
        json.dumps(
            {
                "case_id": c.case_id,
                "query": c.query,
                "relevant_doc_ids": list(c.relevant_doc_ids),
                "reference_answer": c.reference_answer,
                "tags": list(c.tags),
            }
        )
        for c in cases
    ]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
