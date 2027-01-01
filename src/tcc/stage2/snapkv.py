"""SnapKV scoring and index selection.

Scoring follows FasterDecoding/SnapKV@e216ddc8 snapkv_utils.py: softmax of the
last `window` queries over ALL keys (causal inside the window), summed over the
window, then average-pooled with zero padding counted. Queries and keys must
both already carry RoPE.

One adaptation: the official code expands KV heads and evicts per query head,
which stores more KV than the model's own grouped cache. We average the query
heads that share a KV head and evict per KV head. With one query head per KV
head this is identical to the official code.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def compute_snapkv_scores(q_window: torch.Tensor, keys: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Scores for every prompt position before the window: [batch, kv_heads, seq - window]."""
    b, q_heads, w, d = q_window.shape
    kb, kv_heads, seq, kd = keys.shape
    if (b, d) != (kb, kd) or q_heads % kv_heads:
        raise ValueError(f"Incompatible shapes q={tuple(q_window.shape)} k={tuple(keys.shape)}")
    if seq <= w:
        raise ValueError("Sequence must be longer than the observation window")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd and positive")
    groups = q_heads // kv_heads
    q = q_window.float().view(b, kv_heads, groups, w, d)
    logits = q @ keys.float().unsqueeze(2).transpose(-1, -2) / math.sqrt(d)
    future = torch.ones(w, w, dtype=torch.bool, device=keys.device).triu(1)
    logits[..., -w:].masked_fill_(future, torch.finfo(logits.dtype).min)
    votes = logits.softmax(-1)[..., :-w].sum(-2).mean(2)
    return F.avg_pool1d(votes, kernel_size, stride=1, padding=kernel_size // 2)


def select_kv_indices(scores: torch.Tensor, seq_len: int, budget: int, window: int, sink: int = 0) -> torch.Tensor:
    """Ascending prompt positions to keep: [batch, kv_heads, min(seq_len, budget)].

    The budget counts every kept prompt entry, including window and sink.
    """
    b, h, cand = scores.shape
    if cand != seq_len - window:
        raise ValueError("scores must cover every position before the window")
    if budget < window + sink or budget < 1:
        raise ValueError(f"budget {budget} is smaller than window + sink = {window + sink}")
    if seq_len <= budget:
        return torch.arange(seq_len, device=scores.device).expand(b, h, seq_len)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite eviction scores")
    s = scores.clone()
    s[..., :sink] = float("inf")
    top = s.topk(budget - window, dim=-1).indices
    win = torch.arange(seq_len - window, seq_len, device=s.device).expand(b, h, window)
    return torch.cat([top, win], -1).sort(-1).values
