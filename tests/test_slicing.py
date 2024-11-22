from rag_eval_bench.models import EvalCase, EvalPrediction
from rag_eval_bench.slicing import evaluate_by_tag


def test_evaluate_by_tag_groups_cases() -> None:
    cases = [
        EvalCase("c1", "q1", ("d1",), "ans1", tags=("code",)),
        EvalCase("c2", "q2", ("d2",), "ans2", tags=("prose",)),
    ]
    preds = [
        EvalPrediction("c1", ("d1",), ("ans1",), "ans1", 10.0),
        EvalPrediction("c2", ("d9",), ("other",), "wrong", 20.0),
    ]
    slices = evaluate_by_tag(cases, preds, k=1)
    assert slices["code"].mean_recall_at_k == 1.0
    assert slices["prose"].mean_recall_at_k == 0.0
