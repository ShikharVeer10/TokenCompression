"""Comprehensive CPU-runnable pytest suite for src/tcc (Step 8)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcc.data.dedupe import check_context_duplicates, check_dataset_duplicates
from tcc.eval.metrics import exact_match_score, normalize_answer, qa_f1_max, qa_f1_score, rouge_l_f1
from tcc.eval.provenance import REQUIRED_PROVENANCE_FIELDS, validate_row_provenance, write_jsonl_row
from tcc.stage1.baselines import random_sentence_drop, truncate_first_k, truncate_last_k
from tcc.stage1.ecahc import ECAHCConfig, ecahc_compress
from tcc.stage1.entities import extract_entities
from tcc.stage2.bayes_kv import build_token_prior, compute_bayes_kv_scores
from tcc.stage2.kv_memory import analytic_kv_bytes, evict_kv_cache, measure_kv_bytes
from tcc.stage2.snapkv import compute_snapkv_scores, select_kv_indices


def _ws_tokens(text: str) -> int:
    return len(text.split())


# --- Entity extractor (D12) ---
def test_entity_extractor_generic_patterns():
    text = "Host 10.0.0.42 failed at 2026-12-19T10:20:30Z with 0xDEAD, $120.50, 256 MB, RFC-7231."
    kinds = {s.kind for s in extract_entities(text)}
    assert {"ipv4", "iso_timestamp", "hex", "currency", "number_unit", "alnum_id"}.issubset(kinds)


def test_entity_extractor_no_scenario_hardcodes_or_ignorecase():
    # Lowercase ordinary words must NOT match alnum_id (no IGNORECASE).
    text = "audit txn net inc ordinary words without digits"
    assert extract_entities(text) == []


def test_entity_extractor_uuid():
    text = "trace 550e8400-e29b-41d4-a716-446655440000 done"
    spans = extract_entities(text)
    assert len(spans) == 1 and spans[0].kind == "uuid"


# --- Stage 1: ECA-HC and controls ---
def test_ecahc_respects_budget_and_returns_metadata():
    doc = " ".join(f"Sentence number {i} discusses topic {i % 5} with value {i * 10} MB." for i in range(40))
    out, meta = ecahc_compress(doc, "topic 3 value", _ws_tokens, ECAHCConfig(target_ratio=0.5))
    assert meta["compressed_tokens"] <= meta["target_budget"]
    assert 0 < meta["compressed_tokens"] < meta["original_tokens"]
    assert len(out) > 0


def test_ecahc_ablations_toggle_real_components():
    doc = " ".join(f"Fact {i}: system latency is {i + 1} ms on node {i}." for i in range(25))
    _, m_full = ecahc_compress(doc, "node 20 latency", _ws_tokens, ECAHCConfig(target_ratio=0.4))
    _, m_no_q = ecahc_compress(doc, "node 20 latency", _ws_tokens, ECAHCConfig(target_ratio=0.4, use_query=False))
    _, m_no_e = ecahc_compress(doc, "node 20 latency", _ws_tokens, ECAHCConfig(target_ratio=0.4, use_entities=False))
    assert m_full["compressed_tokens"] <= m_full["target_budget"]
    assert m_no_q["compressed_tokens"] <= m_no_q["target_budget"]
    assert m_no_e["compressed_tokens"] <= m_no_e["target_budget"]


def test_stage1_controls_budget():
    doc = " ".join(f"Unique sentence {i} has distinct words alpha{i} beta{i}." for i in range(30))
    for fn in (truncate_first_k, truncate_last_k):
        _, meta = fn(doc, 0.5, _ws_tokens)
        assert meta["compressed_tokens"] <= meta["target_budget"]
    out1, meta1 = random_sentence_drop(doc, 0.5, _ws_tokens, seed=7)
    out2, _ = random_sentence_drop(doc, 0.5, _ws_tokens, seed=7)
    assert out1 == out2
    assert meta1["compressed_tokens"] <= meta1["target_budget"]


# --- Stage 2: SnapKV, Bayes-KV, KV memory ---
def test_snapkv_scores_shape_and_selection():
    torch.manual_seed(0)
    bsz, nq, nkv, seq, obs, sink, dim = 2, 8, 2, 64, 12, 4, 16
    q_obs = torch.randn(bsz, nq, obs, dim)
    k_all = torch.randn(bsz, nkv, seq, dim)
    scores = compute_snapkv_scores(q_obs, k_all, sink_size=sink, kernel_size=5)
    assert scores.shape == (bsz, nkv, seq - sink - obs)
    assert torch.isfinite(scores).all()

    budget = 32
    kept, evicted = select_kv_indices(scores, seq_len=seq, budget=budget, sink_size=sink, obs_len=obs)
    assert kept.shape == (bsz, nkv, budget)
    assert evicted == seq - budget
    # Sorted ascending
    assert torch.all(kept[..., 1:] > kept[..., :-1])
    # Includes sink and window
    assert torch.equal(kept[..., :sink], torch.arange(sink).view(1, 1, sink).expand(bsz, nkv, sink))
    assert torch.equal(kept[..., -obs:], torch.arange(seq - obs, seq).view(1, 1, obs).expand(bsz, nkv, obs))


def test_eviction_noop_when_seq_le_budget():
    scores = torch.rand(1, 2, 10)
    kept, evicted = select_kv_indices(scores, seq_len=20, budget=32, sink_size=4, obs_len=6)
    assert evicted == 0
    assert kept.shape == (1, 2, 20)
    assert torch.equal(kept[0, 0], torch.arange(20))


def test_bayes_kv_gamma_zero_equals_snapkv_bitwise():
    torch.manual_seed(1)
    bsz, nq, nkv, seq, obs, sink, dim = 1, 4, 2, 48, 8, 4, 8
    q_obs = torch.randn(bsz, nq, obs, dim)
    k_all = torch.randn(bsz, nkv, seq, dim)
    s_scores = compute_snapkv_scores(q_obs, k_all, sink_size=sink, kernel_size=3)
    prior = torch.full((seq - sink - obs,), 0.25)
    prior[::5] = 1.0

    b_scores = compute_bayes_kv_scores(s_scores, prior, gamma=0.0)
    assert torch.equal(b_scores, s_scores)

    k_snap, _ = select_kv_indices(s_scores, seq_len=seq, budget=24, sink_size=sink, obs_len=obs)
    k_bayes, _ = select_kv_indices(b_scores, seq_len=seq, budget=24, sink_size=sink, obs_len=obs)
    assert torch.equal(k_snap, k_bayes)


def test_bayes_kv_gamma_full_range_not_capped():
    s = torch.tensor([[[1.0, 0.5, 0.1, 0.0]]])
    p = torch.tensor([0.2, 0.2, 0.2, 1.0])
    out_04 = compute_bayes_kv_scores(s, p, gamma=0.4)
    out_08 = compute_bayes_kv_scores(s, p, gamma=0.8)
    assert not torch.allclose(out_04, out_08)
    assert torch.isfinite(out_08).all()


def test_build_token_prior_from_prompt_only():
    prompt = "addr 192.168.1.1 ok"
    offsets = [(0, 4), (5, 16), (17, 19)]
    prior = build_token_prior(prompt, offsets, p0=0.2)
    assert torch.isclose(prior[0], torch.tensor(0.2))
    assert torch.isclose(prior[1], torch.tensor(1.0))
    assert torch.isclose(prior[2], torch.tensor(0.2))


def test_kv_memory_measured_equals_analytic_and_gather():
    bsz, nkv, seq, dim = 1, 2, 16, 8
    k = torch.randn(bsz, nkv, seq, dim, dtype=torch.float16)
    v = torch.randn(bsz, nkv, seq, dim, dtype=torch.float16)
    measured = measure_kv_bytes([(k, v)])
    analytic = analytic_kv_bytes(1, bsz, nkv, seq, dim, element_size=2)
    assert measured == analytic

    kept = torch.tensor([[[0, 1, 5, 14, 15], [0, 2, 7, 14, 15]]], dtype=torch.long)
    k_new, v_new = evict_kv_cache(k, v, kept)
    assert k_new.shape == (bsz, nkv, 5, dim)
    assert torch.equal(k_new[0, 1, 2], k[0, 1, 7])
    assert torch.equal(v_new[0, 0, 2], v[0, 0, 5])


# --- Dedupe (D13) ---
def test_dedupe_detects_repeated_paragraph():
    para = "This is a long benchmark paragraph that gets repeated verbatim."
    dup = " ".join([para] * 4)
    res = check_context_duplicates(dup)
    assert not res["passed"]
    assert res["repeat_rate"] > 0.5


def test_dedupe_passes_unique_contexts():
    c1 = "First document explains database indexing strategies clearly."
    c2 = "Second document describes distributed consensus protocols."
    res = check_dataset_duplicates([c1, c2])
    assert res["passed"]


# --- Metrics ---
def test_metrics_normalize_em_f1_rouge():
    assert normalize_answer("The quick, brown fox!") == "quick brown fox"
    assert exact_match_score("The Answer.", "answer") == 1.0
    assert math.isclose(qa_f1_score("a quick brown fox", "quick brown fox"), 1.0)
    assert math.isclose(qa_f1_max("paris", ["London", "Paris, France"]), 2.0 / 3.0)
    assert rouge_l_f1("one two three", "one two three") == 1.0
    assert rouge_l_f1("", "nonempty") == 0.0


# --- Provenance ---
def test_provenance_rejects_missing_and_non_gpu_real(tmp_path: Path):
    good = {k: "val" for k in REQUIRED_PROVENANCE_FIELDS}
    good["code_path"] = "gpu_real"
    validate_row_provenance(good)
    out = tmp_path / "r.jsonl"
    write_jsonl_row(out, good)
    assert out.exists()

    bad_missing = dict(good)
    del bad_missing["git_sha"]
    with pytest.raises(ValueError, match="missing required provenance"):
        validate_row_provenance(bad_missing)

    bad_path = dict(good)
    bad_path["code_path"] = "simulated"
    with pytest.raises(ValueError, match="Invalid code_path"):
        validate_row_provenance(bad_path)
