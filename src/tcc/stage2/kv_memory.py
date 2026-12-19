"""Real tensor-based KV-cache eviction and memory accounting (fixes D10)."""

from __future__ import annotations

from typing import Tuple

import torch


def analytic_kv_bytes(
    num_layers: int,
    batch_size: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    element_size: int = 2,
) -> int:
    """Analytic KV-cache size in bytes (2 for K and V)."""
    return 2 * num_layers * batch_size * num_kv_heads * seq_len * head_dim * element_size


def measure_kv_bytes(past_key_values) -> int:
    """Measure exact KV-cache memory directly from cache tensors via nbytes."""
    total = 0
    for layer in past_key_values:
        if isinstance(layer, (tuple, list)) and len(layer) >= 2:
            k, v = layer[0], layer[1]
            total += int(k.nbytes) + int(v.nbytes)
        else:
            raise TypeError(f"Unsupported KV cache layer type: {type(layer)}")
    return total


def evict_kv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    kept_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather K and V tensors along the sequence dimension (dim=2).

    Args:
        k, v: [batch, num_kv_heads, seq_len, head_dim]
        kept_indices: [batch, num_kv_heads, kept_len]
    """
    head_dim = k.shape[-1]
    gather_idx = kept_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
    k_new = torch.gather(k, dim=2, index=gather_idx).contiguous()
    v_new = torch.gather(v, dim=2, index=gather_idx).contiguous()
    return k_new, v_new
