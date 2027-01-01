"""KV-cache eviction and byte accounting on real cache tensors."""
from __future__ import annotations

import torch


def analytic_kv_bytes(num_layers, batch_size, num_kv_heads, seq_len, head_dim, element_size=2) -> int:
    return 2 * num_layers * batch_size * num_kv_heads * seq_len * head_dim * element_size


def measure_kv_bytes(cache) -> int:
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)


def gather_kv(x: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """x: [b, h, seq, d]; kept: [b, h, k] -> [b, h, k, d]."""
    return x.gather(2, kept.unsqueeze(-1).expand(-1, -1, -1, x.shape[-1]))


def evict_layer(layer, kept: torch.Tensor) -> None:
    layer.keys = gather_kv(layer.keys, kept)
    layer.values = gather_kv(layer.values, kept)
