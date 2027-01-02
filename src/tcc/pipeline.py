"""One condition = Stage 1 method + Stage 2 eviction + coupling. No references here."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from tcc import fdhc
from tcc.data.longbench import MAX_NEW_TOKENS, InferenceInput
from tcc.generate import METHODS, Eviction, Generation, generate_many
from tcc.prompting import Prompt, build_prompt
from tcc.stage1 import (ECAHCConfig, Stage1Result, ecahc_compress, random_sentence_drop, truncate_first_k,
                        truncate_last_k)
from tcc.stage1.llmlingua2 import align_kept_words
from tcc.stage2.bayes_kv import build_token_prior

STAGE1 = ("none", "llmlingua2", "longllmlingua", "ecahc", "first_k", "last_k", "random")


@dataclass(frozen=True)
class Condition:
    name: str
    stage1: str = "none"
    retention: Optional[float] = None
    kv_budget: Optional[int] = None  # None = full KV
    gamma: float = 0.0
    prior: Optional[str] = None  # stage1 | shuffled | entity
    seed: int = 0
    evictor: str = "snapkv"  # snapkv | h2o | streaming
    fdhc: Optional[str] = None  # full | kv | kv_shuffled, see tcc/fdhc.py

    def __post_init__(self):
        if self.stage1 not in STAGE1:
            raise ValueError(f"Unknown Stage 1 method {self.stage1!r}")
        if (self.stage1 == "none") != (self.retention is None):
            raise ValueError("retention is required exactly when Stage 1 is used")
        if (self.prior is None) != (self.gamma == 0.0):
            raise ValueError("gamma > 0 and a prior must be set together")
        if self.prior and (self.kv_budget is None or self.stage1 == "none"):
            raise ValueError("Coupling needs both stages")
        if self.evictor not in METHODS or (self.evictor != "snapkv" and (self.kv_budget is None or self.prior)):
            raise ValueError("h2o and streaming need a KV budget and no prior")
        if self.fdhc and (self.fdhc not in fdhc.MODES or self.stage1 != "llmlingua2" or self.kv_budget is None
                          or self.prior or self.evictor != "snapkv"):
            raise ValueError("FDHC needs LLMLingua-2, SnapKV, a KV budget and no prior")

    @property
    def stage1_key(self):
        """Conditions with equal keys see the same prompt and can share one prefill."""
        if self.fdhc == "full":  # its feedback changes the prompt
            return self.stage1, self.retention, ("fdhc", self.kv_budget)
        return self.stage1, self.retention, self.seed if self.stage1 == "random" else None


@dataclass
class Output:
    prediction: str
    stage1: Stage1Result
    stage1_ms: float
    prompt: Prompt
    prior: Optional[torch.Tensor]
    generation: Generation
    fdhc: Optional[dict] = None


def eos_ids(model) -> list:
    e = model.generation_config.eos_token_id
    if e is None:
        raise ValueError("Model has no EOS token configured")
    return list(e) if isinstance(e, (list, tuple)) else [e]


def run_stage1(cond: Condition, item: InferenceInput, tokenizer, llmlingua=None, longllmlingua=None) -> Stage1Result:
    def count(t: str) -> int:
        return len(tokenizer(t, add_special_tokens=False)["input_ids"])

    if cond.stage1 == "none":
        return Stage1Result(item.context)
    if cond.stage1 == "llmlingua2":
        if llmlingua is None:
            raise RuntimeError("LLMLingua-2 is not loaded")
        return llmlingua.compress(item.context, cond.retention)
    if cond.stage1 == "longllmlingua":
        if longllmlingua is None:
            raise RuntimeError("LongLLMLingua is not loaded")
        return longllmlingua.compress(item.context, item.question, cond.retention)
    if cond.stage1 == "ecahc":
        return ecahc_compress(item.context, item.question, count, ECAHCConfig(target_ratio=cond.retention))[0]
    if cond.stage1 == "random":
        return Stage1Result(random_sentence_drop(item.context, cond.retention, count, cond.seed)[0])
    fn = truncate_first_k if cond.stage1 == "first_k" else truncate_last_k
    return Stage1Result(fn(item.context, cond.retention, count)[0])


def run_group(conds: Sequence[Condition], item: InferenceInput, model, tokenizer, llmlingua=None,
              max_new_tokens: int | None = None, longllmlingua=None) -> List[Output]:
    """Run conditions that share Stage 1 with one compression and one prefill."""
    if len({c.stage1_key for c in conds}) != 1:
        raise ValueError("Conditions in a group must share Stage 1")
    t0 = time.perf_counter()
    s1 = run_stage1(conds[0], item, tokenizer, llmlingua, longllmlingua)
    s1_ms = (time.perf_counter() - t0) * 1e3 if conds[0].stage1 != "none" else 0.0
    plan, recovery, t0 = None, None, time.perf_counter()
    if any(c.fdhc for c in conds):
        plan = _FDHCPlan(item, s1, tokenizer)
    if conds[0].fdhc == "full":  # the first prefill and the recovery are part of the cost of Stage 1
        s1, recovery = plan.recover(model, conds[0].kv_budget)
    plan_ms = (time.perf_counter() - t0) * 1e3  # charged to the FDHC conditions only
    prompt = build_prompt(tokenizer, item.dataset, s1.text, item.question)
    limit = getattr(model.config, "max_position_embeddings", None)
    new = max_new_tokens or MAX_NEW_TOKENS[item.dataset]
    if limit and len(prompt.input_ids) + new > limit:
        raise ValueError(f"{item.example_id}: prompt does not fit the model context; no silent truncation")
    priors, evictions = [], []
    for c in conds:
        prior = None
        if c.prior:
            prior = build_token_prior(c.prior, s1.text, prompt.context_start, s1.spans, prompt.offsets, seed=c.seed)
        priors.append(prior)
        segments = plan.segments(prompt, s1, c.seed if c.fdhc == "kv_shuffled" else None) if c.fdhc else None
        evictions.append(None if c.kv_budget is None else
                         Eviction(budget=c.kv_budget, gamma=c.gamma, prior=prior, method=c.evictor, segments=segments))
    ids = torch.tensor([prompt.input_ids], device=model.device)
    gens = generate_many(model, ids, new, eos_ids(model), evictions)
    return [Output(tokenizer.decode(g.token_ids, skip_special_tokens=True), s1, s1_ms + (plan_ms if c.fdhc else 0.0), prompt, p, g,
                   {**(g.fdhc or {}), **(recovery or {})} if c.fdhc else None)
            for g, p, c in zip(gens, priors, conds)]


class _FDHCPlan:
    """What FDHC knows about one example: its segments, their importance, and where each Stage 1 word came from."""

    def __init__(self, item: InferenceInput, s1: Stage1Result, tokenizer):
        self.item, self.s1, self.tokenizer = item, s1, tokenizer
        self.bounds = fdhc.split_segments(item.context, self.count)
        self.importance, self.original = fdhc.context_importance(item.context, self.bounds, item.question, self.count)
        self.locations = fdhc.locate_words(item.context, s1.words)

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def segments(self, prompt: Prompt, s1: Stage1Result, shuffle_seed: Optional[int] = None):
        return fdhc.build_segments(prompt, s1, self.bounds, self.locations, self.importance, self.original,
                                   self.item.question, shuffle_seed)

    def recover(self, model, budget: int):
        """One prefill to see what Stage 2 would keep, then repair the prompt."""
        prompt = build_prompt(self.tokenizer, self.item.dataset, self.s1.text, self.item.question)
        ids = torch.tensor([prompt.input_ids], device=model.device)
        look = Eviction(budget=budget, segments=self.segments(prompt, self.s1))
        report = generate_many(model, ids, 1, eos_ids(model), [look])[0].fdhc
        if report is None:  # the prompt already fits the KV budget
            return self.s1, {"segments_at_risk": 0, "words_restored": 0, "words_removed": 0}
        return fdhc.recover(self.s1, self.item.context, self.bounds, self.locations, self.importance,
                            report["segment_risk"][1:-1], self.count, align_kept_words)


def run_condition(cond: Condition, item: InferenceInput, model, tokenizer, llmlingua=None,
                  max_new_tokens: int | None = None, longllmlingua=None) -> Output:
    return run_group([cond], item, model, tokenizer, llmlingua, max_new_tokens, longllmlingua)[0]
