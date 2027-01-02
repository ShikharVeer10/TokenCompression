"""Common Stage 1 output: text plus an inference-time score for each kept span."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

CountTokens = Callable[[str], int]


@dataclass(frozen=True)
class ScoredSpan:
    start: int  # character offsets into Stage1Result.text
    end: int
    score: float  # in [0, 1]


@dataclass(frozen=True)
class Stage1Result:
    text: str
    spans: Tuple[ScoredSpan, ...] = ()
    words: Tuple[Tuple[str, float, bool], ...] = ()  # LLMLingua-2: every original word, its keep-probability, kept or not


def truncate_to_budget(text: str, budget: int, count_tokens: CountTokens) -> str:
    """Longest whitespace-delimited prefix that fits the budget (may be empty)."""
    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(" ".join(words[:mid])) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo])
