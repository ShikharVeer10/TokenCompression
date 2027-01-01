import pytest
import torch
from conftest import load_reference

from tcc.stage1.types import ScoredSpan
from tcc.stage2 import (analytic_kv_bytes, build_token_prior, compute_bayes_kv_scores, compute_snapkv_scores,
                        gather_kv, select_kv_indices)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_snapkv_equals_official_code(seed, scale):
    off = load_reference("snapkv_utils")
    g = torch.Generator().manual_seed(seed)
    seq, w, cap = 400, 32, 128
    q = torch.randn(1, 4, seq, 64, generator=g) * scale ** 0.5
    k = torch.randn(1, 4, seq, 64, generator=g) * scale ** 0.5
    k[:, :, -w:] += 0.5 * q[:, :, -w:]
    pos = torch.arange(float(seq)).view(1, 1, -1, 1).expand(1, 4, -1, 64)
    _, v = off.SnapKVCluster(window_size=w, max_capacity_prompt=cap, kernel_size=5).update_kv(k, q, pos, None, 1)
    ours = select_kv_indices(compute_snapkv_scores(q[:, :, -w:], k, 5), seq, cap, w)
    assert torch.equal(ours, v[..., 0].long().sort(-1).values)


def test_grouped_heads_average_ungrouped_scores():
    q, k = torch.randn(1, 6, 8, 16), torch.randn(1, 2, 60, 16)
    grouped = compute_snapkv_scores(q, k, 3)
    full = compute_snapkv_scores(q, k.repeat_interleave(3, 1), 3)
    assert torch.allclose(grouped, full.view(1, 2, 3, -1).mean(2), atol=1e-6)


def test_selection_budget_window_sink_and_errors():
    s = torch.rand(1, 3, 90)
    for b in (14, 15, 50, 99, 100, 500):
        idx = select_kv_indices(s, 100, b, window=10, sink=4)
        assert idx.shape[-1] == min(b, 100)
        assert (idx[..., 1:] > idx[..., :-1]).all()
        assert torch.equal(idx[0, 0, :4], torch.arange(4)) and torch.equal(idx[0, 0, -10:], torch.arange(90, 100))
    with pytest.raises(ValueError):
        select_kv_indices(s, 100, 13, window=10, sink=4)
    with pytest.raises(FloatingPointError):
        select_kv_indices(s * float("nan"), 100, 20, window=10)


def test_gamma_zero_is_snapkv_and_gamma_one_is_prior():
    s, p = torch.rand(1, 2, 50), torch.rand(50).clamp_min(0.05)
    assert torch.equal(compute_bayes_kv_scores(s, p, 0.0), s)
    assert torch.allclose(compute_bayes_kv_scores(s, p, 1.0), p.expand(1, 2, 50))
    assert torch.allclose(compute_bayes_kv_scores(s, torch.full((50,), 0.3), 0.5).argsort(-1), s.argsort(-1))
    with pytest.raises(ValueError):
        compute_bayes_kv_scores(s, p, 1.1)


def test_prior_maps_scores_by_offset_and_is_neutral_elsewhere():
    ctx = "aa bb 9 MB"
    off = [(0, 3), (3, 5), (5, 6), (6, 8), (8, 9), (9, 13), (13, 20)]  # context starts at 3
    spans = [ScoredSpan(0, 2, 0.2), ScoredSpan(3, 5, 0.8), ScoredSpan(6, 10, 0.5)]
    p = build_token_prior("stage1", ctx, 3, spans, off)
    assert torch.allclose(p, torch.tensor([0.5, 0.2, 0.5, 0.8, 0.5, 0.5, 0.5]))
    sh = build_token_prior("shuffled", ctx, 3, spans, off, seed=1)
    assert torch.equal(sh[[1, 3, 5]].sort().values, p[[1, 3, 5]].sort().values)
    e = build_token_prior("entity", ctx, 3, [], off)
    assert e[5] == 1.0 and e[1] == pytest.approx(0.05)
    with pytest.raises(ValueError):
        build_token_prior("stage1", ctx, 3, [], off)


def test_gather_and_bytes():
    k = torch.randn(1, 2, 16, 8, dtype=torch.float16)
    kept = torch.tensor([[[0, 1, 15], [0, 7, 15]]])
    assert torch.equal(gather_kv(k, kept)[0, 1, 1], k[0, 1, 7])
    assert 2 * k.nbytes == analytic_kv_bytes(1, 1, 2, 16, 8)
