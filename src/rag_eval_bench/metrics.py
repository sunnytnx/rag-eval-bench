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
