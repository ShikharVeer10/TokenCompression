"""Stage 2: KV-cache eviction modules (SnapKV, Bayes-KV, real memory accounting)."""

from tcc.stage2.snapkv import compute_snapkv_scores, select_kv_indices
from tcc.stage2.bayes_kv import build_token_prior, compute_bayes_kv_scores
from tcc.stage2.kv_memory import measure_kv_bytes, analytic_kv_bytes, evict_kv_cache

__all__ = [
    "compute_snapkv_scores",
    "select_kv_indices",
    "build_token_prior",
    "compute_bayes_kv_scores",
    "measure_kv_bytes",
    "analytic_kv_bytes",
    "evict_kv_cache",
]
