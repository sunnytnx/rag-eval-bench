# rag-eval-bench

Evaluation and regression benchmarking harness for Retrieval-Augmented Generation (RAG) pipelines. Computes retrieval ranking metrics (`Recall@k`, `Precision@k`, `MRR`, `NDCG@k`), generation quality (`token_f1`, `grounding_overlap`, `exact_match`), baseline regression diffs, and Markdown/JSON benchmark reports.

## Metrics Supported

- **Retrieval**: `recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k`
- **Generation**: `exact_match`, `token_f1`, `context_grounding`
- **Regression Runner**: Compares candidate evaluation runs against saved JSON baselines and flags metric regressions beyond tolerance.
## CLI Usage

```bash
python3 examples/quickstart.py
pytest -v
```
