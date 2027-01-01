"""The single greedy generation loop used by every condition.

Budget = prompt entries kept per layer and KV head right after prefill.
Generated tokens are appended afterwards and reported separately.
Positions stay absolute: generated token t has position prompt_len + t.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch

from tcc.stage2.bayes_kv import compute_bayes_kv_scores
from tcc.stage2.kv_memory import evict_layer, measure_kv_bytes
from tcc.stage2.snapkv import compute_snapkv_scores, select_kv_indices

SUPPORTED = ("qwen2", "llama")


@dataclass(frozen=True)
class Eviction:
    budget: int
    window: int = 32
    sink: int = 0
    kernel_size: int = 5
    gamma: float = 0.0
    prior: Optional[torch.Tensor] = None  # one value per prompt token


@dataclass
class Generation:
    token_ids: List[int]
    stop_reason: str  # "eos" or "length"
    prompt_tokens: int
    kept_prompt_tokens: int
    final_cache_tokens: int
    prompt_kv_bytes: int
    kept_indices_sha256: str
    first_top5: List[Tuple[int, float]]
    ttft_ms: float
    evict_ms: float
    decode_ms: float
    kept_indices: List[torch.Tensor] = field(default_factory=list, repr=False)


def _now(device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _apply_rope(q, cos, sin):
    cos, sin = cos.unsqueeze(1).to(q), sin.unsqueeze(1).to(q)
    a, b = q.chunk(2, -1)
    return q * cos + torch.cat((-b, a), -1) * sin


class _QueryRecorder:
    """Keep the last `window` query projections of every layer during prefill."""

    def __init__(self, model, window: int):
        self.q: dict = {}
        self.handles = []
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.self_attn.q_proj.register_forward_hook(self._hook(i, window)))

    def _hook(self, i, window):
        def hook(_m, _inp, out):
            self.q[i] = out[:, -window:].detach().clone()

        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def _check_model(model):
    c = model.config
    if c.model_type not in SUPPORTED:
        raise ValueError(f"Unsupported architecture {c.model_type!r}; verified: {SUPPORTED}")
    if any(t != "full_attention" for t in (getattr(c, "layer_types", None) or [])):
        raise ValueError("Sliding-window attention layers are not supported")


def _next(logits) -> torch.Tensor:
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Model produced non-finite logits (check compute dtype)")
    return logits[:, -1].argmax(-1, keepdim=True)


@torch.inference_mode()
def generate(model, input_ids, max_new_tokens: int, eos_ids: Sequence[int], eviction: Eviction | None = None) -> Generation:
    _check_model(model)
    if input_ids.shape[0] != 1:
        raise ValueError("Batch size must be 1")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    dev, n = input_ids.device, input_ids.shape[1]
    evicting = eviction is not None and n > eviction.budget
    if eviction is not None and eviction.budget < eviction.window + eviction.sink:
        raise ValueError("budget is smaller than window + sink")
    rec = _QueryRecorder(model, eviction.window) if evicting else None
    t0 = _now(dev)
    try:
        # Only the last logit: full logits for a long prompt do not fit a T4.
        out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    finally:
        if rec:
            rec.remove()
    token = _next(out.logits)
    t1 = _now(dev)
    cache = out.past_key_values
    top = out.logits[0, -1].float().topk(5)
    first_top5 = list(zip(top.indices.tolist(), top.values.tolist()))

    kept_all: List[torch.Tensor] = []
    t2 = _now(dev)
    if evicting:
        w = eviction.window
        pos = torch.arange(n - w, n, device=dev).unsqueeze(0)
        for i, layer in enumerate(cache.layers):
            q = rec.q.pop(i).to(layer.keys.device)
            d = layer.keys.shape[-1]
            q = q.view(1, w, -1, d).transpose(1, 2).float()
            q = _apply_rope(q, *model.model.rotary_emb(q, pos))
            scores = compute_snapkv_scores(q, layer.keys, eviction.kernel_size)
            if eviction.gamma > 0:
                if eviction.prior is None or len(eviction.prior) != n:
                    raise ValueError("gamma > 0 needs a prior with one value per prompt token")
                scores = compute_bayes_kv_scores(scores, eviction.prior[: n - w].to(scores.device), eviction.gamma)
            kept = select_kv_indices(scores, n, eviction.budget, w, eviction.sink)
            evict_layer(layer, kept)
            kept_all.append(kept[0].cpu())
    t3 = _now(dev)
    kept_n = cache.get_seq_length()
    if eviction is not None and kept_n > eviction.budget:
        raise AssertionError("KV budget exceeded")
    kv_bytes = measure_kv_bytes(cache)

    eos = set(eos_ids)
    ids = [token.item()]
    t4 = _now(dev)
    while ids[-1] not in eos and len(ids) < max_new_tokens:
        pos = torch.tensor([[n + len(ids) - 1]], device=dev)
        out = model(input_ids=token, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        token = _next(out.logits)
        ids.append(token.item())
    t5 = _now(dev)
    digest = hashlib.sha256(b"".join(k.numpy().astype("<i8").tobytes() for k in kept_all) or f"all:{n}".encode())
    return Generation(
        token_ids=ids, stop_reason="eos" if ids[-1] in eos else "length", prompt_tokens=n,
        kept_prompt_tokens=kept_n, final_cache_tokens=cache.get_seq_length(), prompt_kv_bytes=kv_bytes,
        kept_indices_sha256=digest.hexdigest(), first_top5=first_top5, ttft_ms=(t1 - t0) * 1e3,
        evict_ms=(t3 - t2) * 1e3, decode_ms=(t5 - t4) * 1e3, kept_indices=kept_all,
    )
