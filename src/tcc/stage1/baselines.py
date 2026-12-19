"""Stage 1 control baselines: first-k, last-k, and seeded random sentence drop."""

from __future__ import annotations

import math
import random
from typing import Callable, List, Tuple

from tcc.stage1.ecahc import split_sentences


def truncate_first_k(
    context: str,
    target_ratio: float,
    count_tokens: Callable[[str], int],
) -> Tuple[str, dict]:
    sentences = split_sentences(context)
    orig_tokens = count_tokens(context)
    budget = max(1, int(math.floor(orig_tokens * target_ratio)))
    kept: List[str] = []
    used = 0
    for s in sentences:
        t = count_tokens(s)
        if used + t > budget and kept:
            break
        kept.append(s)
        used += t
    out = " ".join(kept)
    return out, {"original_tokens": orig_tokens, "compressed_tokens": count_tokens(out), "target_budget": budget}


def truncate_last_k(
    context: str,
    target_ratio: float,
    count_tokens: Callable[[str], int],
) -> Tuple[str, dict]:
    sentences = split_sentences(context)
    orig_tokens = count_tokens(context)
    budget = max(1, int(math.floor(orig_tokens * target_ratio)))
    kept: List[str] = []
    used = 0
    for s in reversed(sentences):
        t = count_tokens(s)
        if used + t > budget and kept:
            break
        kept.append(s)
        used += t
    kept.reverse()
    out = " ".join(kept)
    return out, {"original_tokens": orig_tokens, "compressed_tokens": count_tokens(out), "target_budget": budget}


def random_sentence_drop(
    context: str,
    target_ratio: float,
    count_tokens: Callable[[str], int],
    seed: int = 42,
) -> Tuple[str, dict]:
    sentences = split_sentences(context)
    orig_tokens = count_tokens(context)
    budget = max(1, int(math.floor(orig_tokens * target_ratio)))
    rng = random.Random(seed)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    chosen: List[int] = []
    used = 0
    for idx in order:
        t = count_tokens(sentences[idx])
        if used + t > budget and chosen:
            continue
        chosen.append(idx)
        used += t
    chosen.sort()
    out = " ".join(sentences[i] for i in chosen)
    return out, {
        "original_tokens": orig_tokens,
        "compressed_tokens": count_tokens(out),
        "target_budget": budget,
        "seed": seed,
    }
