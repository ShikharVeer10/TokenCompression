import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import yaml
from verify_results import check, gates, rebuild

from tcc.data.longbench import InferenceInput
from tcc.eval import REQUIRED_PROVENANCE_FIELDS
from tcc.pipeline import Condition
from tcc.runner import make_row

ITEM = InferenceInput("hotpotqa", "x", "Alpha beta gamma delta. " * 12, "Which?")


def test_verifier_accepts_good_row_and_catches_tampering(model, tokenizer):
    r = make_row(Condition("kv", kv_budget=64), ITEM, ["alpha"], model.half(), tokenizer, max_new_tokens=4)
    model.float()
    r |= {k: "v" for k in REQUIRED_PROVENANCE_FIELDS} | {"code_path": "gpu_real", "status": "ok"}
    assert check(r, ITEM, ["alpha"]) == []
    for field, value in {"prediction": "alpha", "references": ["z"], "context_sha256": "0", "kept_prompt_tokens": 65,
                         "prompt_kv_bytes": 1, "generated_tokens": 99, "git_sha": ""}.items():
        bad = copy.deepcopy(r)
        bad[field] = value
        assert check(bad, ITEM, ["alpha"]), field


def test_rebuild_catches_changed_answer_and_prompt(model, tokenizer):
    for cond in (Condition("full"), Condition("e", stage1="ecahc", retention=0.5)):
        r = make_row(cond, ITEM, ["alpha"], model, tokenizer, max_new_tokens=4) | {"status": "ok"}
        assert rebuild(r, ITEM, tokenizer) == []
        assert rebuild({**r, "prediction": r["prediction"] + "x"}, ITEM, tokenizer) == ["decoded answer"]
        assert rebuild({**r, "prompt_sha256": "0"}, ITEM, tokenizer) == ["rebuilt prompt"]


def test_gates_report_failures():
    spec = yaml.safe_load((Path(__file__).parents[1] / "configs/gates.yaml").read_text("utf-8"))["gates"]
    r = {"status": "ok", "code_path": "gpu_real", "warmup_runs_per_condition": 3, "context_tokens_before": 100,
         "context_tokens_after": 60, "evicted_prompt_tokens": 5, "condition_spec": {"retention": 0.6, "kv_budget": 64}}
    texts = ["One sentence here. Another sentence here."]
    status = lambda rows, t=texts: {g: s for g, s, _ in gates(rows, t, spec)}
    good = status([r])
    assert all(good[g] == "PASS" for g in ("budget_compliance", "deduplication", "eviction_triggered", "provenance", "warmup_discarded"))
    assert status([{**r, "context_tokens_after": 63}])["budget_compliance"] == "FAIL"
    assert status([{**r, "evicted_prompt_tokens": 0}])["eviction_triggered"] == "FAIL"
    assert status([{k: v for k, v in r.items() if k != "warmup_runs_per_condition"}])["warmup_discarded"] == "FAIL"
    assert status([r], ["The same sentence again. " * 4])["deduplication"] == "FAIL"
