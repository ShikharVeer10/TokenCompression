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
from typing import Callable, List, Sequence, Set, Tuple

from tcc.stage1.entities import extract_entities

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
    count_tokens: Callable[[str], int],
    config: ECAHCConfig | None = None,
) -> Tuple[str, dict]:
    """Select sentences up to the target token budget using MMR/coverage scoring.

    Returns (compressed_text, metadata).
    """
    cfg = config or ECAHCConfig()
    if not (0.0 < cfg.target_ratio <= 1.0):
        raise ValueError(f"target_ratio must be in (0, 1], got {cfg.target_ratio}")

    sentences = split_sentences(context)
    orig_tokens = count_tokens(context)
    target_budget = max(1, int(math.floor(orig_tokens * cfg.target_ratio)))

    if not sentences or orig_tokens <= target_budget:
        return context, {
            "original_tokens": orig_tokens,
            "compressed_tokens": orig_tokens,
            "target_budget": target_budget,
            "selected_indices": list(range(len(sentences))),
        }

    q_words = _tokenize_words(query) if cfg.use_query else set()
    sent_words = [_tokenize_words(s) for s in sentences]
    sent_tokens = [max(1, count_tokens(s)) for s in sentences]
    doc_freq = Counter(w for ws in sent_words for w in ws)
    max_df = max(doc_freq.values()) if doc_freq else 1
    sent_entity_counts = [len(extract_entities(s)) if cfg.use_entities else 0 for s in sentences]
    max_ent = max(sent_entity_counts) if sent_entity_counts else 0

    remaining = set(range(len(sentences)))
    selected: List[int] = []
    covered_words: Set[str] = set()
    used_tokens = 0

    while remaining:
        best_idx = None
        best_score = -1e18
        for i in remaining:
            if used_tokens + sent_tokens[i] > target_budget and selected:
                continue

            words = sent_words[i]
            q_score = (len(words & q_words) / float(len(q_words))) if (cfg.use_query and q_words) else 0.0

            if cfg.use_coverage and words:
                new_words = words - covered_words
                cov_score = sum(doc_freq[w] / max_df for w in new_words) / float(len(words))
            else:
                cov_score = 0.0

            if cfg.use_redundancy and selected:
                red_score = max(_jaccard(words, sent_words[j]) for j in selected)
            else:
                red_score = 0.0

            ent_score = (
                (sent_entity_counts[i] / float(max_ent)) if (cfg.use_entities and max_ent > 0) else 0.0
            )

            score = (
                cfg.alpha_query * q_score
                + cfg.beta_coverage * cov_score
                + cfg.entity_bonus * ent_score
                - cfg.gamma_redundancy * red_score
            )
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx is None:
            break
        remaining.remove(best_idx)
        selected.append(best_idx)
        used_tokens += sent_tokens[best_idx]
        covered_words |= sent_words[best_idx]

        if used_tokens >= target_budget:
            break

    selected.sort()
    compressed = " ".join(sentences[i] for i in selected)
    comp_tokens = count_tokens(compressed)
    return compressed, {
        "original_tokens": orig_tokens,
        "compressed_tokens": comp_tokens,
        "target_budget": target_budget,
        "achieved_ratio": comp_tokens / float(max(1, orig_tokens)),
        "selected_indices": selected,
    }
