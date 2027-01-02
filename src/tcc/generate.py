"""The single greedy generation loop used by every condition.

Budget = prompt entries kept per layer and KV head right after prefill.
Generated tokens are appended afterwards and reported separately.
Positions stay absolute: generated token t has position prompt_len + t.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch

from tcc.fdhc import Segments, reallocate
from tcc.stage2.bayes_kv import compute_bayes_kv_scores
from tcc.stage2.kv_memory import evict_layer, measure_kv_bytes
from tcc.stage2.snapkv import compute_snapkv_scores, select_kv_indices

SUPPORTED = ("qwen2", "llama")
METHODS = ("snapkv", "h2o", "streaming")


@dataclass(frozen=True)
class Eviction:
    """snapkv: window + positions most attended by the window.
    h2o: most recent half + positions most attended by the whole prompt (FMInference/H2O@ac75c2a8
    H2OKVCache_LayerWise, applied once after prefill, per KV head).
    streaming: first 4 positions + most recent ones (StreamingLLM selection, original positions kept).
    """

    budget: int
    window: int = 32
    sink: int = 0
    kernel_size: int = 5
    gamma: float = 0.0
    prior: Optional[torch.Tensor] = None  # one value per prompt token
    method: str = "snapkv"
    segments: Optional[Segments] = None  # FDHC: move slots between prompt segments after SnapKV has chosen

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown eviction method {self.method!r}")
        if self.method != "snapkv" and self.gamma:
            raise ValueError("Coupling is defined for SnapKV scores only")
        if self.segments is not None and (self.method != "snapkv" or self.gamma or self.sink):
            raise ValueError("FDHC works on plain SnapKV scores")
        if self.method == "h2o":
            object.__setattr__(self, "window", self.budget // 2)
        if self.method == "streaming":
            object.__setattr__(self, "sink", 4)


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
    fdhc: Optional[dict] = None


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


class _ReceivedAttention:
    """H2O scores: attention each prompt position receives, summed over all prompt queries, per KV head.

    Computed layer by layer during prefill, because the queries of every layer do not fit in memory together.
    Its time is kept apart so that it can be charged to eviction, not to the prefill.
    """

    def __init__(self, model, chunk: int = 128):
        self.scores: dict = {}
        self.ms, self.chunk, self.q = 0.0, chunk, None
        self.handles = []
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.self_attn.q_proj.register_forward_hook(self._save))
            self.handles.append(layer.self_attn.register_forward_hook(self._score(i), with_kwargs=True))

    def _save(self, _m, _inp, out):
        self.q = out.detach()

    def _score(self, i):
        def hook(_m, _args, kwargs, _out):
            start = _now(self.q.device)
            keys = kwargs["past_key_values"].layers[i].keys
            _, kv, n, d = keys.shape
            q = _apply_rope(self.q.view(1, n, -1, d).transpose(1, 2).float(), *kwargs["position_embeddings"])
            q = q.reshape(kv, -1, n, d)
            k = keys[0].float().unsqueeze(1).transpose(-1, -2) / math.sqrt(d)
            total = torch.zeros(kv, n, device=keys.device)
            for a in range(0, n, self.chunk):
                b = min(n, a + self.chunk)
                logits = q[:, :, a:b] @ k[..., :b]
                future = torch.ones(b - a, b - a, dtype=torch.bool, device=keys.device).triu(1)
                logits[..., a:b].masked_fill_(future, torch.finfo(logits.dtype).min)
                total[:, :b] += logits.softmax(-1).sum(-2).mean(1)
            self.scores[i], self.q = total.unsqueeze(0), None
            self.ms += (_now(keys.device) - start) * 1e3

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


def _evict(model, cache, n: int, ev: Eviction, rec, received):
    """A new cache holding only the kept entries, the kept positions of each layer, and the FDHC report."""
    before, after, moved, instr = [], [], [], []
    dev = cache.layers[0].keys.device
    new, kept_all, w = copy.copy(cache), [], ev.window
    new.layers = [copy.copy(layer) for layer in cache.layers]
    for i, layer in enumerate(new.layers):
        if ev.method == "snapkv":
            q = rec.q[i][:, -w:].to(dev)
            d = layer.keys.shape[-1]
            q = q.view(1, w, -1, d).transpose(1, 2).float()
            q = _apply_rope(q, *model.model.rotary_emb(q, torch.arange(n - w, n, device=dev).unsqueeze(0)))
            scores = compute_snapkv_scores(q, layer.keys, ev.kernel_size)
            if ev.gamma > 0:
                if ev.prior is None or len(ev.prior) != n:
                    raise ValueError("gamma > 0 needs a prior with one value per prompt token")
                scores = compute_bayes_kv_scores(scores, ev.prior[: n - w].to(scores.device), ev.gamma)
        elif ev.method == "h2o":
            scores = received.scores[i][..., : n - w]
        else:
            scores = torch.arange(n - w, device=dev, dtype=torch.float32).expand(1, layer.keys.shape[1], n - w)
        kept = select_kv_indices(scores, n, ev.budget, w, ev.sink)
        if ev.segments is not None:
            own, *step = reallocate(scores[0], kept[0], n, w, ev.segments)
            fixed = ev.segments.protected[ev.segments.token_segment].to(own.device)
            instr.append((fixed[own].sum(-1) - fixed[kept[0]].sum(-1)).double())
            kept = own.unsqueeze(0)
            for rows, x in zip((before, after, moved), step):
                rows.append(x)
        evict_layer(layer, kept)
        kept_all.append(kept[0].cpu())
    if ev.segments is None:
        return new, kept_all, None
    before, after, moved = torch.cat(before), torch.cat(after), torch.cat(moved)
    return new, kept_all, {
        "heads_changed": (moved > 0).double().mean().item(), "slots_moved_per_head": moved.mean().item(),
        "slots_to_instructions_per_head": torch.cat(instr).mean().item(),
        "max_risk_before": before.amax(-1).mean().item(), "max_risk_after": after.amax(-1).mean().item(),
        "segment_risk": before.mean(0).tolist()}


@torch.inference_mode()
def generate_many(model, input_ids, max_new_tokens: int, eos_ids: Sequence[int],
                  evictions: Sequence[Optional[Eviction]]) -> List[Generation]:
    """One prefill, then one independent greedy generation per eviction setting (None = full cache)."""
    _check_model(model)
    if input_ids.shape[0] != 1:
        raise ValueError("Batch size must be 1")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not evictions:
        raise ValueError("evictions must not be empty")
    dev, n = input_ids.device, input_ids.shape[1]
    for ev in evictions:
        if ev is not None and ev.budget < ev.window + ev.sink:
            raise ValueError("budget is smaller than window + sink")
    active = [ev for ev in evictions if ev is not None and n > ev.budget]
    windows = [ev.window for ev in active if ev.method == "snapkv"]
    rec = _QueryRecorder(model, max(windows)) if windows else None
    received = _ReceivedAttention(model) if any(ev.method == "h2o" for ev in active) else None
    t0 = _now(dev)
    try:
        # Only the last logit: full logits for a long prompt do not fit a T4.
        out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    finally:
        for hook in (rec, received):
            if hook:
                hook.remove()
    first = _next(out.logits)
    ttft_ms = (_now(dev) - t0) * 1e3 - (received.ms if received else 0.0)
    base = out.past_key_values
    top = out.logits[0, -1].float().topk(5)
    first_top5 = list(zip(top.indices.tolist(), top.values.tolist()))
    del out

    results: List[Optional[Generation]] = [None] * len(evictions)
    # Settings that evict go first, so the full cache is only extended once nothing else needs it.
    for j in sorted(range(len(evictions)), key=lambda j: evictions[j] is None or n <= evictions[j].budget):
        ev = evictions[j]
        t2 = _now(dev)
        if ev is not None and n > ev.budget:
            cache, kept_all, report = _evict(model, base, n, ev, rec, received)
        else:
            cache, kept_all, report = copy.copy(base), [], None
            cache.layers = [copy.copy(layer) for layer in base.layers]
        evict_ms = (_now(dev) - t2) * 1e3 + (received.ms if kept_all and ev.method == "h2o" else 0.0)
        kept_n = cache.get_seq_length()
        if ev is not None and kept_n > ev.budget:
            raise AssertionError("KV budget exceeded")
        kv_bytes = measure_kv_bytes(cache)
        if all(r is not None for k, r in enumerate(results) if k != j):
            base = None  # last setting: free the shared cache as decoding replaces it

        eos, token = set(eos_ids), first
        ids = [token.item()]
        t4 = _now(dev)
        while ids[-1] not in eos and len(ids) < max_new_tokens:
            pos = torch.tensor([[n + len(ids) - 1]], device=dev)
            step = model(input_ids=token, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = _next(step.logits)
            ids.append(token.item())
        decode_ms = (_now(dev) - t4) * 1e3
        digest = hashlib.sha256(b"".join(k.numpy().astype("<i8").tobytes() for k in kept_all) or f"all:{n}".encode())
        results[j] = Generation(
            token_ids=ids, stop_reason="eos" if ids[-1] in eos else "length", prompt_tokens=n,
            kept_prompt_tokens=kept_n, final_cache_tokens=cache.get_seq_length(), prompt_kv_bytes=kv_bytes,
            kept_indices_sha256=digest.hexdigest(), first_top5=first_top5, ttft_ms=ttft_ms,
            evict_ms=evict_ms, decode_ms=decode_ms, kept_indices=kept_all, fdhc=report,
        )
    return results


def generate(model, input_ids, max_new_tokens: int, eos_ids: Sequence[int], eviction: Eviction | None = None) -> Generation:
    return generate_many(model, input_ids, max_new_tokens, eos_ids, [eviction])[0]
