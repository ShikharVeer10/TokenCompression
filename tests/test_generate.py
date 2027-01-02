import copy

import pytest
import torch

import tcc.generate as G
from tcc.generate import Eviction, generate, generate_many
from tcc.stage2 import analytic_kv_bytes, compute_snapkv_scores


def ids(n, seed=0):
    return torch.randint(1, 299, (1, n), generator=torch.Generator().manual_seed(seed))


def hf(model, x, new, eos):
    return model.generate(x, max_new_tokens=new, do_sample=False, eos_token_id=eos, pad_token_id=0)[0, x.shape[1]:].tolist()


@pytest.mark.parametrize("seed", range(4))
def test_loop_equals_transformers_generate(model, seed):
    x = ids(120 + seed, seed)
    ref = hf(model, x, 24, [299])
    assert generate(model, x, 24, [299]).token_ids == ref
    eos = [ref[7]]  # force an early stop
    out = generate(model, x, 24, eos)
    assert out.token_ids == hf(model, x, 24, eos) and out.stop_reason == "eos"


@pytest.mark.parametrize("budget", [100, 101, 4096])
def test_budget_at_least_prompt_is_identity(model, budget):
    x = ids(100)
    a, b = generate(model, x, 20, [299]), generate(model, x, 20, [299], Eviction(budget))
    assert a.token_ids == b.token_ids and a.first_top5 == b.first_top5 and b.kept_prompt_tokens == 100


@pytest.mark.parametrize("budget", [32, 40, 99])
def test_budget_bytes_and_counts(model, budget):
    out = generate(model, ids(100), 10, [], Eviction(budget))
    c = model.config
    assert out.kept_prompt_tokens == budget and out.final_cache_tokens == budget + 9
    assert out.prompt_kv_bytes == analytic_kv_bytes(c.num_hidden_layers, 1, c.num_key_value_heads, budget, 8, 4)
    assert all(k.shape == (c.num_key_value_heads, budget) for k in out.kept_indices)


def test_gamma_zero_matches_snapkv_and_prior_changes_selection(model):
    x, prior = ids(150), torch.rand(150).clamp_min(0.05)
    snap = generate(model, x, 8, [], Eviction(60))
    zero = generate(model, x, 8, [], Eviction(60, gamma=0.0, prior=prior))
    some = generate(model, x, 8, [], Eviction(60, gamma=0.7, prior=prior))
    assert snap.kept_indices_sha256 == zero.kept_indices_sha256 and snap.token_ids == zero.token_ids
    assert some.kept_indices_sha256 != snap.kept_indices_sha256


def test_positions_after_eviction_match_masked_full_cache(model, monkeypatch):
    """Evicting entries must equal keeping everything and masking those entries."""
    n, budget, x = 90, 50, ids(90, 3)
    kept = torch.cat([torch.arange(0, 36, 2), torch.arange(n - 32, n)])
    monkeypatch.setattr(G, "select_kv_indices", lambda s, *a: kept.expand(1, s.shape[1], budget))
    got = generate(model, x, 12, [], Eviction(budget)).token_ids
    with torch.inference_mode():
        out = model(x, use_cache=True)
        cache, tok, want = out.past_key_values, out.logits[:, -1:].argmax(-1), []
        mask = torch.zeros(1, n, dtype=torch.long)
        mask[:, kept] = 1
        for t in range(12):
            want.append(tok.item())
            mask = torch.cat([mask, torch.ones(1, 1, dtype=torch.long)], 1)
            tok = model(tok, attention_mask=mask, position_ids=torch.tensor([[n + t]]), past_key_values=cache,
                        use_cache=True).logits[:, -1:].argmax(-1)
    assert got == want


def test_captured_queries_reproduce_true_attention(model, monkeypatch):
    """Hooked, RoPE-rotated queries must give the model's own attention weights."""
    n, w, x = 80, 32, ids(80, 5)
    seen = []
    monkeypatch.setattr(G, "compute_snapkv_scores",
                        lambda q, k, ks: (seen.append((q.clone(), k.clone())), compute_snapkv_scores(q, k, ks))[1])
    generate(model, x, 1, [], Eviction(50))
    eager = copy.deepcopy(model)
    eager.set_attn_implementation("eager")
    with torch.inference_mode():
        att = eager(x, output_attentions=True).attentions
    for (q, k), a in zip(seen, att, strict=True):
        votes = a[:, :, -w:, : n - w].sum(-2).view(1, 2, 4, -1).mean(2)
        assert torch.allclose(compute_snapkv_scores(q, k, 1), votes, atol=1e-5)


def test_non_finite_logits_raise(model):
    bad = copy.deepcopy(model)
    bad.lm_head.weight.data.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        generate(bad, ids(40), 2, [])


def test_shared_prefill_equals_separate_runs(model):
    x, prior = ids(150, 7), torch.rand(150).clamp_min(0.05)
    evs = [None, Eviction(60), Eviction(40), Eviction(60, gamma=0.5, prior=prior), Eviction(60, method="h2o"),
           Eviction(60, method="streaming"), Eviction(500), None]
    for ev, got in zip(evs, generate_many(model, x, 12, [], evs), strict=True):
        want = generate(model, x, 12, [], ev)
        assert (got.token_ids, got.kept_indices_sha256, got.prompt_kv_bytes, got.final_cache_tokens, got.first_top5) == (
            want.token_ids, want.kept_indices_sha256, want.prompt_kv_bytes, want.final_cache_tokens, want.first_top5)


def test_streaming_keeps_first_four_and_most_recent(model):
    out = generate(model, ids(100), 2, [], Eviction(40, method="streaming"))
    assert all(k.tolist() == [*range(4), *range(64, 100)] for row in out.kept_indices for k in row)


@pytest.mark.parametrize("n", [90, 300])  # below and above one scoring chunk
def test_h2o_matches_official_rule_on_true_attention(model, n):
    x, budget = ids(n, 5), 40
    eager = copy.deepcopy(model)
    eager.set_attn_implementation("eager")
    with torch.inference_mode():
        att = eager(x, output_attentions=True).attentions
    out = generate(model, x, 1, [], Eviction(budget, method="h2o"))
    for a, kept in zip(att, out.kept_indices, strict=True):
        # official: score = attn.sum(0).sum(1); keep top hh_size before the recent part, plus the recent part
        score = a.view(2, 4, n, n).mean(1).sum(1)
        top = score[:, : n - 20].topk(20).indices.sort().values
        want = torch.cat([top, torch.arange(n - 20, n).expand(2, 20)], 1)
        assert torch.equal(kept, want)


def test_eviction_settings_are_validated():
    for bad in (dict(method="x"), dict(method="h2o", gamma=0.5)):
        with pytest.raises(ValueError):
            Eviction(40, **bad)
