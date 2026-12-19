"""Exact Bayes-KV prior construction and scoring (fixes D11).

Formula:
    s_norm = (s - s_min) / (s_max - s_min + eps_norm)   in [0, 1]
    P_i    = 1.0 if token i overlaps a generic entity span in the PROMPT, else P0
    score  = (s_norm + eps) ** (1 - gamma) * (P ** gamma)

No cap on gamma: valid over the full [0, 1] range.
When gamma == 0.0, score is strictly monotonic in SnapKV score s, so top-k
selection equals SnapKV exactly (bitwise index equality).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch

from tcc.stage1.entities import extract_entities


def build_token_prior(
    prompt_text: str,
    offset_mapping: Sequence[Tuple[int, int]],
    p0: float = 0.25,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build per-token prior tensor strictly from prompt text (never ground truth).

    Args:
        prompt_text: inference-time prompt string
        offset_mapping: sequence of (char_start, char_end) pairs per token
        p0: background prior in (0, 1] for non-entity tokens
    """
    if not (0.0 < p0 <= 1.0):
        raise ValueError(f"p0 must be in (0, 1], got {p0}")

    n_tokens = len(offset_mapping)
    prior = torch.full((n_tokens,), fill_value=p0, device=device, dtype=dtype)
    if n_tokens == 0 or not prompt_text:
        return prior

    spans = extract_entities(prompt_text)
    if not spans:
        return prior

    starts = torch.tensor([o[0] for o in offset_mapping], device=device, dtype=torch.long)
    ends = torch.tensor([o[1] for o in offset_mapping], device=device, dtype=torch.long)

    # Vectorised overlap check per entity span (few spans, all token positions in parallel).
    valid_tok = ends > starts
    entity_mask = torch.zeros((n_tokens,), device=device, dtype=torch.bool)
    for sp in spans:
        entity_mask |= valid_tok & (starts < sp.end) & (ends > sp.start)

    prior[entity_mask] = 1.0
    return prior


def compute_bayes_kv_scores(
    snapkv_scores: torch.Tensor,
    cand_prior: torch.Tensor,
    gamma: float = 0.2,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply Bayes-KV prior weighting to SnapKV candidate scores.

    Args:
        snapkv_scores: [batch, num_kv_heads, cand_len]
        cand_prior: [cand_len] or [batch, cand_len] or [batch, 1, cand_len]
        gamma: prior weight in [0.0, 1.0] (no cap)
        eps: smoothing constant added to s_norm before exponentiation
    """
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")

    if gamma == 0.0:
        # Exact identity with SnapKV scores (bitwise index equality).
        return snapkv_scores

    s = snapkv_scores.float()
    s_min = s.min(dim=-1, keepdim=True).values
    s_max = s.max(dim=-1, keepdim=True).values
    denom = (s_max - s_min).clamp_min(1e-12)
    s_norm = (s - s_min) / denom

    p = cand_prior.to(device=s.device, dtype=torch.float32)
    while p.ndim < s.ndim:
        p = p.unsqueeze(0)
    p = p.clamp_min(eps)

    return ((s_norm + eps) ** (1.0 - gamma)) * (p ** gamma)
