"""Real SnapKV scoring and index selection (fixes D11).

Computes attention using the actual observation-window QUERY states:
  attn = softmax(Q_obs @ K_cand^T / sqrt(d_head))
over candidate positions (excluding sink and window), pools query heads
grouped by GQA ratio to each KV head, aggregates across the observation
window, applies 1D avg-pool smoothing with kernel size k, and selects
per-KV-head top-k indices alongside fixed sink and recent window tokens.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def compute_snapkv_scores(
    q_obs: torch.Tensor,
    k_all: torch.Tensor,
    sink_size: int = 4,
    kernel_size: int = 5,
    agg: str = "mean",
) -> torch.Tensor:
    """Compute per-KV-head SnapKV importance scores for candidate positions.

    Args:
        q_obs: [batch, num_q_heads, obs_len, head_dim]
        k_all: [batch, num_kv_heads, seq_len, head_dim]
        sink_size: number of initial sink tokens excluded from candidate scoring
        kernel_size: 1D avg-pool kernel size (0 or 1 disables pooling)
        agg: aggregation over observation window ("mean" or "sum")

    Returns:
        scores: [batch, num_kv_heads, cand_len] where
                cand_len = max(0, seq_len - sink_size - obs_len)
    """
    if q_obs.ndim != 4 or k_all.ndim != 4:
        raise ValueError(f"Expected 4D tensors, got q_obs={q_obs.shape}, k_all={k_all.shape}")

    bsz, num_q_heads, obs_len, head_dim = q_obs.shape
    bsz_k, num_kv_heads, seq_len, head_dim_k = k_all.shape
    if bsz != bsz_k or head_dim != head_dim_k:
        raise ValueError("Batch size and head_dim must match between q_obs and k_all.")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")

    cand_end = seq_len - obs_len
    cand_len = cand_end - sink_size
    if cand_len <= 0:
        return torch.empty((bsz, num_kv_heads, 0), device=k_all.device, dtype=torch.float32)

    group_size = num_q_heads // num_kv_heads
    # Expand KV heads to match Q heads for dot product
    k_cand = k_all[:, :, sink_size:cand_end, :].repeat_interleave(group_size, dim=1)

    scale = 1.0 / math.sqrt(head_dim)
    # Compute in float32 for numerical stability
    logits = torch.matmul(q_obs.float(), k_cand.float().transpose(-2, -1)) * scale
    attn = F.softmax(logits, dim=-1)  # [B, num_q_heads, obs_len, cand_len]

    if agg == "mean":
        per_q = attn.mean(dim=-2)  # [B, num_q_heads, cand_len]
    elif agg == "sum":
        per_q = attn.sum(dim=-2)
    else:
        raise ValueError(f"Unsupported agg='{agg}', expected 'mean' or 'sum'.")

    # GQA pooling: average query heads within each KV head group
    per_kv = per_q.view(bsz, num_kv_heads, group_size, cand_len).mean(dim=2)

    if kernel_size and kernel_size > 1:
        pad = kernel_size // 2
        pooled = F.avg_pool1d(
            per_kv.reshape(bsz * num_kv_heads, 1, cand_len),
            kernel_size=kernel_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )
        per_kv = pooled.view(bsz, num_kv_heads, cand_len)[..., :cand_len]

    return per_kv


def select_kv_indices(
    scores: torch.Tensor,
    seq_len: int,
    budget: int,
    sink_size: int = 4,
    obs_len: int = 32,
) -> Tuple[torch.Tensor, int]:
    """Select sorted KV indices to retain for each batch and KV head.

    Returns:
        kept_indices: [batch, num_kv_heads, min(seq_len, budget)] sorted ascending
        evicted_tokens: seq_len - kept_indices.shape[-1]
    """
    bsz, num_kv_heads, cand_len = scores.shape
    if seq_len <= budget:
        idx = torch.arange(seq_len, device=scores.device, dtype=torch.long)
        return idx.view(1, 1, seq_len).expand(bsz, num_kv_heads, seq_len).contiguous(), 0

    fixed = sink_size + obs_len
    if budget < fixed:
        raise ValueError(f"budget ({budget}) must be >= sink_size + obs_len ({fixed}).")

    k_keep = budget - fixed
    if k_keep > cand_len:
        raise ValueError(f"k_keep ({k_keep}) exceeds candidate length ({cand_len}).")

    sink_idx = torch.arange(sink_size, device=scores.device, dtype=torch.long)
    sink_idx = sink_idx.view(1, 1, sink_size).expand(bsz, num_kv_heads, sink_size)

    win_idx = torch.arange(seq_len - obs_len, seq_len, device=scores.device, dtype=torch.long)
    win_idx = win_idx.view(1, 1, obs_len).expand(bsz, num_kv_heads, obs_len)

    if k_keep > 0:
        topk_rel = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False).indices
        cand_idx = topk_rel + sink_size
        combined = torch.cat([sink_idx, cand_idx, win_idx], dim=-1)
    else:
        combined = torch.cat([sink_idx, win_idx], dim=-1)

    kept_sorted, _ = torch.sort(combined, dim=-1)
    evicted = seq_len - kept_sorted.shape[-1]
    return kept_sorted, evicted
