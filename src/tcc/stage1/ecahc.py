"""ECA-HC: Query-aware, coverage- and redundancy-aware extractive selection.

Honestly framed as MMR/coverage-style sentence selection with an optional
generic entity safeguard. Supports ablations over every real component:
- use_entities: toggle generic entity safeguard
- use_query: toggle query-relevance term
- use_coverage: toggle document-coverage term
- use_redundancy: toggle MMR redundancy penalty
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Set, Tuple

from tcc.stage1.entities import extract_entities
from tcc.stage1.types import CountTokens, ScoredSpan, Stage1Result, truncate_to_budget

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class ECAHCConfig:
    target_ratio: float = 0.5
    alpha_query: float = 0.5
    beta_coverage: float = 0.3
    gamma_redundancy: float = 0.4
    entity_bonus: float = 0.35
    use_entities: bool = True
    use_query: bool = True
    use_coverage: bool = True
    use_redundancy: bool = True


def split_sentences(text: str) -> List[str]:
    """Split text into non-empty stripped sentences."""
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _tokenize_words(text: str) -> Set[str]:
    return {w.lower() for w in _WORD_RE.findall(text)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def ecahc_compress(
    context: str,
    query: str,
    count_tokens: CountTokens,
    config: ECAHCConfig | None = None,
) -> Tuple[Stage1Result, dict]:
    """Greedy sentence selection under a hard token budget.

    Each step adds the sentence with the highest marginal utility among those
    that still fit. Exact duplicate sentences are considered once. The marginal
    utility at selection time, min-max scaled over kept sentences, is the
    Stage 1 score that can be carried into Stage 2.
    """
    cfg = config or ECAHCConfig()
    if not (0.0 < cfg.target_ratio <= 1.0):
        raise ValueError(f"target_ratio must be in (0, 1], got {cfg.target_ratio}")

    sentences: List[str] = []
    seen: Set[str] = set()
    for s in split_sentences(context):
        key = " ".join(s.lower().split())
        if key not in seen:
            seen.add(key)
            sentences.append(s)
    original = count_tokens(context)
    budget = max(1, math.floor(original * cfg.target_ratio))
    if not sentences:
        raise ValueError("ECA-HC received an empty context")

    q_words = _tokenize_words(query) if cfg.use_query else set()
    words = [_tokenize_words(s) for s in sentences]
    cost = [max(1, count_tokens(s)) for s in sentences]
    doc_freq = Counter(w for ws in words for w in ws)
    max_df = max(doc_freq.values(), default=1)
    ents = [len(extract_entities(s)) if cfg.use_entities else 0 for s in sentences]
    max_ent = max(ents)
    static = [
        (cfg.alpha_query * len(w & q_words) / len(q_words) if q_words else 0.0)
        + (cfg.entity_bonus * e / max_ent if max_ent else 0.0)
        for w, e in zip(words, ents)
    ]
    redundancy = [0.0] * len(sentences)
    covered: Set[str] = set()

    def utility(i: int) -> float:
        value = static[i]
        if cfg.use_coverage and words[i]:
            value += cfg.beta_coverage * sum(doc_freq[w] / max_df for w in words[i] - covered) / len(words[i])
        if cfg.use_redundancy:
            value -= cfg.gamma_redundancy * redundancy[i]
        return value

    remaining = list(range(len(sentences)))
    picked: List[Tuple[int, float]] = []
    used = 0
    while True:
        remaining = [i for i in remaining if used + cost[i] <= budget]
        if not remaining:
            break
        scores = [(utility(i), -i) for i in remaining]  # ties: earliest sentence
        best, neg = max(scores)
        i = -neg
        remaining.remove(i)
        picked.append((i, best))
        used += cost[i]
        covered |= words[i]
        if cfg.use_redundancy:
            for j in remaining:
                redundancy[j] = max(redundancy[j], _jaccard(words[j], words[i]))

    def build() -> Stage1Result:
        lo = min(v for _, v in picked)
        span = max(v for _, v in picked) - lo
        text, spans = "", []
        for i, v in sorted(picked):
            text += " " if text else ""
            spans.append(ScoredSpan(len(text), len(text) + len(sentences[i]), (v - lo) / span if span > 0 else 1.0))
            text += sentences[i]
        return Stage1Result(text, tuple(spans))

    result = None
    while picked:
        result = build()
        if count_tokens(result.text) <= budget:  # joining can add tokens
            break
        picked.pop()
        result = None
    if result is None:  # no sentence fits: hard-truncate the best one
        i = max(range(len(sentences)), key=lambda j: (utility(j), -j))
        text = truncate_to_budget(sentences[i], budget, count_tokens)
        result = Stage1Result(text, (ScoredSpan(0, len(text), 1.0),))
        picked = [(i, 1.0)]
    return result, {
        "original_tokens": original,
        "compressed_tokens": count_tokens(result.text),
        "target_budget": budget,
        "selected_sentences": [sentences[i] for i, _ in sorted(picked)],
    }
