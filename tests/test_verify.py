import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from verify_results import check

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
