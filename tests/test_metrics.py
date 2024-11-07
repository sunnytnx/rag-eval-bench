import pytest

from rag_eval_bench.metrics import (
    context_grounding,
    exact_match,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    token_f1,
)
from rag_eval_bench.models import EvalError


def test_retrieval_metrics() -> None:
    ret = ["d2", "d1", "d4"]
    rel = ["d1", "d3"]
    assert recall_at_k(ret, rel, k=2) == pytest.approx(0.5)
    assert precision_at_k(ret, rel, k=2) == pytest.approx(0.5)
    assert mrr(ret, rel) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(ret, rel, k=3) < 1.0
    with pytest.raises(EvalError):
        recall_at_k(ret, rel, k=0)


def test_generation_metrics() -> None:
    assert exact_match("RRF merges ranks!", "rrf merges ranks") == 1.0
    assert token_f1("hybrid search engine", "hybrid vector search") == pytest.approx(2 / 3)
    assert context_grounding("RRF merges lists", ["RRF merges sparse and dense lists"]) == 1.0
