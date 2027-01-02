import ast
import dataclasses
from pathlib import Path

import pytest
import torch

from tcc.data.longbench import InferenceInput, load_longbench
from tcc.pipeline import Condition, run_condition, run_group
from tcc.prompting import build_prompt
from tcc.runner import make_row, make_rows, provenance

CTX = " ".join(f"Item {i} in zone {i % 7} used {i * 3} MB on host-{i}." for i in range(25))
ITEM = InferenceInput("hotpotqa", "x1", CTX, "Which host is in zone 3?")
CONDS = [
    Condition("full"),
    Condition("s1", "ecahc", 0.5),
    Condition("decoupled", "ecahc", 0.5, 200),
    Condition("coupled", "ecahc", 0.5, 200, 0.5, "stage1"),
    Condition("shuffled", "ecahc", 0.5, 200, 0.5, "shuffled"),
    Condition("entity", "ecahc", 0.5, 200, 0.5, "entity"),
]


def test_context_offsets(tokenizer):
    p = build_prompt(tokenizer, "hotpotqa", CTX, ITEM.question)
    assert p.text[p.context_start : p.context_start + len(CTX)] == CTX
    assert "{" not in p.text and ITEM.question in p.text


@pytest.mark.parametrize("cond", CONDS, ids=lambda c: c.name)
def test_gold_answers_cannot_change_inference(model, tokenizer, cond):
    a = make_row(cond, ITEM, ["host-3"], model, tokenizer, max_new_tokens=6)
    b = make_row(cond, ITEM, ["zone 5 host-5 999 MB", "other"], model, tokenizer, max_new_tokens=6)
    for key in ("stage1_sha256", "prompt_sha256", "kept_indices_sha256", "token_ids", "prediction", "first_top5"):
        assert a[key] == b[key], key


def test_inference_code_cannot_reach_references():
    assert {f.name for f in dataclasses.fields(InferenceInput)} == {"dataset", "example_id", "context", "question"}
    src = Path(__file__).parents[1] / "src" / "tcc"
    files = [src / "pipeline.py", src / "generate.py", src / "prompting.py", *(src / "stage1").glob("*.py"),
             *(src / "stage2").glob("*.py")]
    for f in files:
        names = {n.module or "" for n in ast.walk(ast.parse(f.read_text("utf-8"))) if isinstance(n, ast.ImportFrom)}
        names |= {a.name for n in ast.walk(ast.parse(f.read_text("utf-8"))) if isinstance(n, ast.Import) for a in n.names}
        assert not any(n.startswith(("tcc.eval", "tcc.runner")) for n in names), f


def test_coupled_and_decoupled_differ_only_in_prior(model, tokenizer):
    d, c = (run_condition(x, ITEM, model, tokenizer, max_new_tokens=4) for x in CONDS[2:4])
    assert d.stage1 == c.stage1 and d.prompt == c.prompt
    assert d.generation.kept_prompt_tokens == c.generation.kept_prompt_tokens == 200
    assert d.generation.kept_indices_sha256 != c.generation.kept_indices_sha256


def test_group_rows_equal_single_rows(model, tokenizer):
    group = [*CONDS[1:5], Condition("h", "ecahc", 0.5, 200, evictor="h2o"), Condition("st", "ecahc", 0.5, 200, evictor="streaming")]
    timed = {"stage1_ms", "ttft_ms", "evict_ms", "decode_ms", "timestamp_utc", "conditions_sharing_prefill"}
    for c, got in zip(group, make_rows(group, ITEM, ["host-3"], model, tokenizer, max_new_tokens=6), strict=True):
        want = make_row(c, ITEM, ["host-3"], model, tokenizer, max_new_tokens=6)
        assert {k: v for k, v in got.items() if k not in timed} == {k: v for k, v in want.items() if k not in timed}
    with pytest.raises(ValueError, match="share Stage 1"):
        run_group(CONDS[:2], ITEM, model, tokenizer)


def test_invalid_conditions_raise():
    for bad in (dict(stage1="ecahc"), dict(stage1="ecahc", retention=0.5, kv_budget=99, gamma=0.5),
                dict(kv_budget=99, gamma=0.5, prior="stage1"), dict(stage1="nope", retention=0.5), dict(evictor="h2o"), dict(kv_budget=99, evictor="nope")):
        with pytest.raises(ValueError):
            Condition("bad", **bad)


@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU-only check")
def test_no_cpu_results():
    with pytest.raises(RuntimeError, match="CUDA"):
        provenance("m", "r", "nf4-fp16", {}, 0)


def test_wrong_archive_raises(tmp_path):
    p = tmp_path / "data.zip"
    p.write_bytes(b"not longbench")
    with pytest.raises(ValueError, match="checksum"):
        load_longbench("qasper", p)
