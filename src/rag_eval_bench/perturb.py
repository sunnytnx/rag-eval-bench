"""Query perturbation helpers for robustness evaluation."""

from __future__ import annotations

import re


def drop_stopwords_query(query: str) -> str:
    """Produce a keyword-compressed query variant."""
    stops = {"the", "a", "an", "is", "are", "what", "how", "do", "does"}
    words = [w for w in re.findall(r"[A-Za-z0-9_]+", query) if w.lower() not in stops]
    return " ".join(words) or query


def lowercase_no_punct(query: str) -> str:
    """Normalize casing and strip trailing punctuation."""
    return re.sub(r"[^a-z0-9\s]", "", query.lower()).strip()
