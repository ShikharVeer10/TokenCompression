"""Exact and near-duplicate checks for benchmark contexts (fixes D13).

Prevents repeated-paragraph artifacts (e.g., 1 paragraph duplicated 4x).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Set, Tuple

from tcc.stage1.ecahc import split_sentences

_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _shingles(text: str, k: int = 5) -> Set[Tuple[str, ...]]:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def check_context_duplicates(text: str, max_repeat_rate: float = 0.01) -> Dict[str, object]:
    """Check repeated-sentence rate inside a single context string."""
    sents = [s.strip().lower() for s in split_sentences(text) if len(s.strip()) > 10]
    if not sents:
        return {"total_sentences": 0, "unique_sentences": 0, "repeat_rate": 0.0, "passed": True}
    counts = Counter(sents)
    repeats = sum(c - 1 for c in counts.values() if c > 1)
    rate = repeats / float(len(sents))
    return {
        "total_sentences": len(sents),
        "unique_sentences": len(counts),
        "repeated_sentences": repeats,
        "repeat_rate": rate,
        "passed": rate <= max_repeat_rate,
    }


def check_dataset_duplicates(
    contexts: Sequence[str],
    max_within_repeat_rate: float = 0.01,
    near_dup_jaccard: float = 0.85,
) -> Dict[str, object]:
    """Check within-context sentence repeats and cross-sample near-duplicates."""
    within_failures: List[int] = []
    shingle_sets: List[Set[Tuple[str, ...]]] = []

    for idx, ctx in enumerate(contexts):
        res = check_context_duplicates(ctx, max_repeat_rate=max_within_repeat_rate)
        if not res["passed"]:
            within_failures.append(idx)
        shingle_sets.append(_shingles(ctx))

    exact_pairs: List[Tuple[int, int]] = []
    near_pairs: List[Tuple[int, int, float]] = []
    n = len(contexts)
    for i in range(n):
        for j in range(i + 1, n):
            if contexts[i].strip() == contexts[j].strip():
                exact_pairs.append((i, j))
                continue
            a, b = shingle_sets[i], shingle_sets[j]
            if not a or not b:
                continue
            inter = len(a & b)
            if inter == 0:
                continue
            jacc = inter / float(len(a | b))
            if jacc >= near_dup_jaccard:
                near_pairs.append((i, j, jacc))

    return {
        "num_contexts": n,
        "within_failures": within_failures,
        "exact_duplicate_pairs": exact_pairs,
        "near_duplicate_pairs": near_pairs,
        "passed": len(within_failures) == 0 and len(exact_pairs) == 0 and len(near_pairs) == 0,
    }
