# RAG Evaluation Metrics Guide

- **Recall@k**: Measures whether the retriever surfaces relevant documents in the top-k window.
- **MRR & NDCG@k**: Penalize placing the best evidence deep in the ranking.
- **Token F1 & Grounding**: Catch ungrounded claims or answer drift even when retrieval succeeds.
