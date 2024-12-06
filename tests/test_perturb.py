from pathlib import Path

from rag_eval_bench.datasets import load_eval_cases
from rag_eval_bench.perturb import drop_stopwords_query, lowercase_no_punct


def test_query_perturbations_and_sample_fixture() -> None:
    assert drop_stopwords_query("What is the BM25 formula?") == "BM25 formula"
    assert lowercase_no_punct("Explain RRF!") == "explain rrf"
    cases = load_eval_cases(Path("examples/sample_cases.jsonl"))
    assert len(cases) == 2
