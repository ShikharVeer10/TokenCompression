"""Stage 1 controls: first-k, last-k and seeded random sentences. Hard budget."""
from __future__ import annotations

import math
import random
from typing import Iterable, List, Tuple

from tcc.stage1.ecahc import split_sentences
from tcc.stage1.types import CountTokens, truncate_to_budget


def _budget(context: str, ratio: float, count_tokens: CountTokens) -> Tuple[int, int]:
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"target_ratio must be in (0, 1], got {ratio}")
    n = count_tokens(context)
    return n, max(1, math.floor(n * ratio))


def _select(context, ratio, count_tokens, order: Iterable[int], sentences: List[str], stop_at_first_misfit: bool):
    original, budget = _budget(context, ratio, count_tokens)
    order = list(order)
    chosen: List[int] = []
    used = 0
    for i in order:
        cost = count_tokens(sentences[i])
        if used + cost > budget:
            if stop_at_first_misfit:
                break
            continue
        chosen.append(i)
        used += cost
    out = " ".join(sentences[i] for i in sorted(chosen))
    while chosen and count_tokens(out) > budget:  # joining can add tokens
        chosen.pop()
        out = " ".join(sentences[i] for i in sorted(chosen))
    if not chosen and order:
        out = truncate_to_budget(sentences[order[0]], budget, count_tokens)
    return out, {"original_tokens": original, "compressed_tokens": count_tokens(out), "target_budget": budget}


def truncate_first_k(context: str, target_ratio: float, count_tokens: CountTokens):
    s = split_sentences(context)
    return _select(context, target_ratio, count_tokens, range(len(s)), s, True)


def truncate_last_k(context: str, target_ratio: float, count_tokens: CountTokens):
    s = split_sentences(context)
    return _select(context, target_ratio, count_tokens, reversed(range(len(s))), s, True)


def random_sentence_drop(context: str, target_ratio: float, count_tokens: CountTokens, seed: int = 42):
    s = split_sentences(context)
    order = list(range(len(s)))
    random.Random(seed).shuffle(order)
    out, meta = _select(context, target_ratio, count_tokens, order, s, False)
    return out, {**meta, "seed": seed}
