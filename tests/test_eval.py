import random

import pytest
from conftest import load_reference

from tcc.data.dedupe import check_context_duplicates, check_dataset_duplicates
from tcc.eval import REQUIRED_PROVENANCE_FIELDS, score, validate_row_provenance


def test_scorer_equals_official_longbench():
    off = load_reference("longbench_metrics")
    rng = random.Random(0)
    vocab = ["The", "a", "cat,", "sat.", "Paris", "U.S.", "state-of-the-art", "42", "\n", "yes", "an", "é"]
    text = lambda: " ".join(rng.choice(vocab) for _ in range(rng.randint(0, 12)))
    pairs = [(text(), text()) for _ in range(300)] + [("", ""), ("", "x"), (".", "."), ("the", "a")]
    for p, r in pairs:
        assert score("qa_f1", p, [r]) == off.qa_f1_score(p, r)
        assert score("rouge_l", p, [r]) == off.rouge_score(p, r)


def test_best_reference_wins():
    assert score("qa_f1", "paris", ["London", "Paris"]) == 1.0
    with pytest.raises(ValueError):
        score("qa_f1", "x", [])


def test_provenance():
    good = {k: "v" for k in REQUIRED_PROVENANCE_FIELDS} | {"code_path": "gpu_real"}
    validate_row_provenance(good)
    for bad in ({**good, "git_sha": ""}, {**good, "code_path": "simulated"}):
        with pytest.raises(ValueError):
            validate_row_provenance(bad)


def test_dedupe():
    assert not check_context_duplicates(" ".join(["This paragraph is repeated verbatim."] * 4))["passed"]
    assert check_dataset_duplicates(["First text on indexing.", "Second text on consensus."])["passed"]
