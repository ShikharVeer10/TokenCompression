"""One condition = Stage 1 method + Stage 2 eviction + coupling. No references here."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import torch

from tcc.data.longbench import MAX_NEW_TOKENS, InferenceInput
from tcc.generate import Eviction, Generation, generate
from tcc.prompting import Prompt, build_prompt
from tcc.stage1 import (ECAHCConfig, Stage1Result, ecahc_compress, random_sentence_drop, truncate_first_k,
                        truncate_last_k)
from tcc.stage2.bayes_kv import build_token_prior

STAGE1 = ("none", "llmlingua2", "ecahc", "first_k", "last_k", "random")


@dataclass(frozen=True)
class Condition:
    name: str
    stage1: str = "none"
    retention: Optional[float] = None
    kv_budget: Optional[int] = None  # None = full KV
    gamma: float = 0.0
    prior: Optional[str] = None  # stage1 | shuffled | entity
    seed: int = 0

    def __post_init__(self):
        if self.stage1 not in STAGE1:
            raise ValueError(f"Unknown Stage 1 method {self.stage1!r}")
        if (self.stage1 == "none") != (self.retention is None):
            raise ValueError("retention is required exactly when Stage 1 is used")
        if (self.prior is None) != (self.gamma == 0.0):
            raise ValueError("gamma > 0 and a prior must be set together")
        if self.prior and (self.kv_budget is None or self.stage1 == "none"):
            raise ValueError("Coupling needs both stages")


@dataclass
class Output:
    prediction: str
    stage1: Stage1Result
    stage1_ms: float
    prompt: Prompt
    prior: Optional[torch.Tensor]
    generation: Generation


def eos_ids(model) -> list:
    e = model.generation_config.eos_token_id
    if e is None:
        raise ValueError("Model has no EOS token configured")
    return list(e) if isinstance(e, (list, tuple)) else [e]


def run_stage1(cond: Condition, item: InferenceInput, tokenizer, llmlingua=None) -> Stage1Result:
    def count(t: str) -> int:
        return len(tokenizer(t, add_special_tokens=False)["input_ids"])

    if cond.stage1 == "none":
        return Stage1Result(item.context)
    if cond.stage1 == "llmlingua2":
        if llmlingua is None:
            raise RuntimeError("LLMLingua-2 is not loaded")
        return llmlingua.compress(item.context, cond.retention)
    if cond.stage1 == "ecahc":
        return ecahc_compress(item.context, item.question, count, ECAHCConfig(target_ratio=cond.retention))[0]
    if cond.stage1 == "random":
        return Stage1Result(random_sentence_drop(item.context, cond.retention, count, cond.seed)[0])
    fn = truncate_first_k if cond.stage1 == "first_k" else truncate_last_k
    return Stage1Result(fn(item.context, cond.retention, count)[0])


def run_condition(cond: Condition, item: InferenceInput, model, tokenizer, llmlingua=None,
                  max_new_tokens: int | None = None) -> Output:
    t0 = time.perf_counter()
    s1 = run_stage1(cond, item, tokenizer, llmlingua)
    s1_ms = (time.perf_counter() - t0) * 1e3 if cond.stage1 != "none" else 0.0
    prompt = build_prompt(tokenizer, item.dataset, s1.text, item.question)
    limit = getattr(model.config, "max_position_embeddings", None)
    new = max_new_tokens or MAX_NEW_TOKENS[item.dataset]
    if limit and len(prompt.input_ids) + new > limit:
        raise ValueError(f"{item.example_id}: prompt does not fit the model context; no silent truncation")
    prior = eviction = None
    if cond.kv_budget is not None:
        if cond.prior:
            prior = build_token_prior(cond.prior, s1.text, prompt.context_start, s1.spans, prompt.offsets, seed=cond.seed)
        eviction = Eviction(budget=cond.kv_budget, gamma=cond.gamma, prior=prior)
    ids = torch.tensor([prompt.input_ids], device=model.device)
    gen = generate(model, ids, new, eos_ids(model), eviction)
    return Output(tokenizer.decode(gen.token_ids, skip_special_tokens=True), s1, s1_ms, prompt, prior, gen)
