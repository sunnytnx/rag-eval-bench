"""Information retrieval and answer generation evaluation metrics."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from .models import EvalError

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if k <= 0:
        raise EvalError("k must be positive")
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    hits = set(retrieved[:k]) & rel_set
    return len(hits) / len(rel_set)


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if k <= 0:
        raise EvalError("k must be positive")
    top = list(retrieved[:k])
    if not top:
        return 0.0
    rel_set = set(relevant)
    return sum(1 for doc_id in top if doc_id in rel_set) / len(top)


def mrr(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    rel_set = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if k <= 0:
        raise EvalError("k must be positive")
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if " ".join(_normalize_tokens(prediction)) == " ".join(_normalize_tokens(reference)) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = _normalize_tokens(prediction)
    ref_toks = _normalize_tokens(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(ref_toks)
    return (2 * prec * rec) / (prec + rec)


def context_grounding(answer: str, contexts: Sequence[str]) -> float:
    ans_toks = set(_normalize_tokens(answer))
    if not ans_toks:
        return 0.0
    ctx_toks = set()
    for ctx in contexts:
        ctx_toks.update(_normalize_tokens(ctx))
    return len(ans_toks & ctx_toks) / len(ans_toks)
