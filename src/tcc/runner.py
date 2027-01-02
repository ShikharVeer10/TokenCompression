"""Turn one (condition, example) into one result row. References enter only at scoring."""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Sequence

import torch

from tcc.data.longbench import METRIC, REVISION, InferenceInput
from tcc.eval.metrics import score
from tcc.pipeline import Condition, run_group

ROOT = Path(__file__).resolve().parents[2]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def provenance(model_id: str, model_revision: str, precision: str, config: dict, seed: int) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required; result rows are never produced on CPU")
    from importlib.metadata import version

    import transformers

    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files are modified; commit first so the recorded git_sha is true")
    return {
        "git_sha": git("rev-parse", "HEAD"), "config_hash": sha(json.dumps(config, sort_keys=True)),
        "model_id": model_id, "model_revision": model_revision, "precision": precision,
        "dataset_revision": REVISION, "gpu_name": torch.cuda.get_device_name(0), "seed": seed,
        "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
        "llmlingua": version("llmlingua"), "bitsandbytes": version("bitsandbytes"),
        "code_path": "gpu_real",
    }


def make_row(cond: Condition, item: InferenceInput, references: Sequence[str], model, tokenizer, llmlingua=None,
             max_new_tokens: int | None = None, longllmlingua=None) -> dict:
    return make_rows([cond], item, references, model, tokenizer, llmlingua, max_new_tokens, longllmlingua)[0]


def make_rows(conds: Sequence[Condition], item: InferenceInput, references: Sequence[str], model, tokenizer,
              llmlingua=None, max_new_tokens: int | None = None, longllmlingua=None) -> list:
    """One row per condition. Conditions must share Stage 1; peak_vram_bytes is the peak of the whole group."""
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    outs = run_group(conds, item, model, tokenizer, llmlingua, max_new_tokens, longllmlingua)
    peak = torch.cuda.max_memory_allocated() if model.device.type == "cuda" else None
    return [_row(c, item, references, model, tokenizer, o, peak, len(conds)) for c, o in zip(conds, outs)]


def _row(cond, item, references, model, tokenizer, out, peak, shared) -> dict:
    g, metric = out.generation, METRIC[item.dataset]
    layers, heads = model.config.num_hidden_layers, model.config.num_key_value_heads
    return {
        "dataset": item.dataset, "example_id": item.example_id, "condition": cond.name,
        "condition_spec": dataclasses.asdict(cond), "context_sha256": item.context_sha256,
        "stage1_sha256": sha(out.stage1.text), "prompt_sha256": sha(out.prompt.text),
        "context_tokens_before": len(tokenizer(item.context, add_special_tokens=False)["input_ids"]),
        "context_tokens_after": len(tokenizer(out.stage1.text, add_special_tokens=False)["input_ids"]),
        "prompt_tokens": g.prompt_tokens, "kept_prompt_tokens": g.kept_prompt_tokens,
        "evicted_prompt_tokens": g.prompt_tokens - g.kept_prompt_tokens, "final_cache_tokens": g.final_cache_tokens,
        "kept_indices_sha256": g.kept_indices_sha256, "prompt_kv_bytes": g.prompt_kv_bytes,
        "kv_shape": {"layers": layers, "kv_heads": heads, "head_dim": g.prompt_kv_bytes // (2 * layers * heads * g.kept_prompt_tokens * 2), "element_size": 2},
        "generated_tokens": len(g.token_ids), "stop_reason": g.stop_reason, "token_ids": g.token_ids,
        "first_top5": g.first_top5, "prediction": out.prediction, "references": list(references),
        "metrics": {metric: score(metric, out.prediction, references)},
        "stage1_ms": out.stage1_ms, "ttft_ms": g.ttft_ms, "evict_ms": g.evict_ms, "decode_ms": g.decode_ms,
        "fdhc": out.fdhc, "peak_vram_bytes": peak, "conditions_sharing_prefill": shared,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def load_model(model_id: str, revision: str, precision: str, attn: str = "sdpa"):
    """precision: nf4-fp16 | nf4-bf16 | nf4-fp32 (compute dtype) | bf16 | fp16."""
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    quant, _, comp = precision.rpartition("-")
    if quant not in ("", "nf4") or comp not in dtypes or (not quant and comp == "fp32"):
        raise ValueError(f"Unknown precision {precision!r}")
    dtype = dtypes[comp]
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=dtype) if quant else None
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype, quantization_config=cfg,
                                                 device_map={"": 0}, attn_implementation=attn)
    return model.eval(), tok
