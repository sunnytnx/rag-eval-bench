"""Quickstart showing RAG evaluation metrics, runner, and baseline diffing."""

from rag_eval_bench import EvalCase, EvalPrediction, EvalRunner, compare_baselines, render_markdown_report


def main() -> None:
    cases = [
        EvalCase("c1", "What is RRF?", ("d1",), "Reciprocal rank fusion merges rankings."),
        EvalCase("c2", "What is MMR?", ("d2",), "Maximal marginal relevance improves diversity."),
    ]
    base_preds = [
        EvalPrediction("c1", ("d1", "d3"), ("Reciprocal rank fusion merges rankings.",), "RRF merges rankings.", 45.0),
        EvalPrediction("c2", ("d4", "d2"), ("Maximal marginal relevance improves diversity.",), "MMR improves diversity.", 62.0),
    ]
    cand_preds = [
        EvalPrediction("c1", ("d1",), ("Reciprocal rank fusion merges rankings.",), "Reciprocal rank fusion merges rankings.", 35.0),
        EvalPrediction("c2", ("d2",), ("Maximal marginal relevance improves diversity.",), "Maximal marginal relevance improves diversity.", 40.0),
    ]
    runner = EvalRunner(k=2)
    base_rep = runner.evaluate_predictions(cases, base_preds, run_name="v1-bm25")
    cand_rep = runner.evaluate_predictions(cases, cand_preds, run_name="v2-hybrid")
    diff = compare_baselines(base_rep, cand_rep)
    print(render_markdown_report(cand_rep))
    print("Regression check passed:", diff.passed, "Deltas:", diff.deltas)


if __name__ == "__main__":
    main()
