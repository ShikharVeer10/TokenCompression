"""Bayes-KV: SnapKV scores weighted by a Stage 1 prior.

    score = (s_norm + eps)^(1 - gamma) * P^gamma

s_norm is the per-head min-max normalised SnapKV score. This is a
prior-weighted heuristic, not a Bayesian posterior.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torch

from tcc.stage1.entities import extract_entities
from tcc.stage1.types import ScoredSpan

PRIOR_KINDS = ("stage1", "shuffled", "entity")


def build_token_prior(
    kind: str,
    context: str,
    context_start: int,
    spans: Sequence[ScoredSpan],
    offsets: Sequence[Tuple[int, int]],
    p_min: float = 0.05,
    seed: int = 0,
) -> torch.Tensor:
    """Prior for each prompt token, from inference-time information only.

    A context token takes the character-weighted mean score of the spans it
    overlaps. Tokens outside the context (template, instructions, question) and
    context tokens without a score have no Stage 1 information; they get the
    mean context prior, so the coupling gives them no advantage of its own.
    """
    if kind not in PRIOR_KINDS:
        raise ValueError(f"Unknown prior {kind!r}; expected one of {PRIOR_KINDS}")
    if not 0.0 < p_min < 1.0:
        raise ValueError("p_min must be in (0, 1)")
    n = len(context)
    score = torch.zeros(n + 1, dtype=torch.float64)
    has = torch.zeros(n + 1, dtype=torch.float64)
    if kind == "entity":
        has[1:] = 1.0
        for e in extract_entities(context):
            score[e.start + 1 : e.end + 1] = 1.0
    else:
        if not spans:
            raise ValueError("This Stage 1 method provides no scores, so it cannot supply a prior")
        for sp in spans:
            if not (0 <= sp.start < sp.end <= n and 0.0 <= sp.score <= 1.0):
                raise ValueError(f"Invalid span {sp}")
            score[sp.start + 1 : sp.end + 1] = sp.score
            has[sp.start + 1 : sp.end + 1] = 1.0
    cs, ch = score.cumsum(0), has.cumsum(0)
    off = torch.as_tensor(offsets, dtype=torch.long) - context_start
    lo, hi = off[:, 0].clamp(0, n), off[:, 1].clamp(0, n)
    weight = ch[hi] - ch[lo]
    known = weight > 0
    if not known.any():
        raise ValueError("No prompt token overlaps a scored span: offset mapping is wrong")
    vals = ((cs[hi] - cs[lo])[known] / weight[known]).clamp(p_min, 1.0)
    if kind == "shuffled":
        vals = vals[torch.randperm(len(vals), generator=torch.Generator().manual_seed(seed))]
    prior = torch.full((len(offsets),), vals.mean().item(), dtype=torch.float32)
    prior[known] = vals.float()
    return prior


def compute_bayes_kv_scores(snapkv_scores: torch.Tensor, prior: torch.Tensor, gamma: float, eps: float = 1e-6):
    """snapkv_scores: [batch, kv_heads, cand]; prior: [cand] in (0, 1]."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if prior.shape != snapkv_scores.shape[-1:]:
        raise ValueError("prior must have one value per candidate")
    if gamma == 0.0:
        return snapkv_scores  # exactly SnapKV
    if not ((prior > 0) & (prior <= 1)).all():
        raise ValueError("prior values must be in (0, 1]")
    s = snapkv_scores.float()
    lo, hi = s.amin(-1, keepdim=True), s.amax(-1, keepdim=True)
    s_norm = (s - lo) / (hi - lo).clamp_min(torch.finfo(s.dtype).tiny)
    return (s_norm + eps) ** (1.0 - gamma) * prior.to(s) ** gamma
