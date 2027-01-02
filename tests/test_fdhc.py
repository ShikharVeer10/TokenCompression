import dataclasses

import pytest
import torch

from tcc import fdhc
from tcc.data.longbench import InferenceInput
from tcc.pipeline import Condition, run_condition, run_group
from tcc.runner import make_row, make_rows
from tcc.stage1.llmlingua2 import align_kept_words
from tcc.stage1.types import Stage1Result

CTX = " ".join([*(f"Item {i} in zone {i % 7} used {i * 3} MB on HOST-{i}." for i in range(30)),
                *("the rest of this report is plain filler text with nothing of note." for _ in range(20))])
ITEM = InferenceInput("musique", "x1", CTX, "Which HOST is in zone 3?")


class FakeLingua:
    """Drops every third word and some identifiers, like a compressor that does not know they matter."""

    def compress(self, context, rate):
        words = tuple(("\u2581" + w, 0.1 + 0.8 * ((i * 7) % 11) / 11, i % 3 != 0 and not (w.startswith("HOST") and i % 2))
                      for i, w in enumerate(context.split()))
        text = "".join(t.replace("\u2581", " ") for t, _, k in words if k).strip()
        return Stage1Result(text, align_kept_words(text, [(t, p) for t, p, k in words if k]), words)


C = dict(stage1="llmlingua2", retention=0.6, kv_budget=400)
DEC, KV, SHUF, FULL = (Condition("d", **C), Condition("kv", **C, fdhc="kv"), Condition("s", **C, fdhc="kv_shuffled"),
                       Condition("f", **C, fdhc="full"))


def segs(sizes, importance, original=None, protected=None):
    return fdhc.Segments(torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes)),
                         torch.tensor(importance, dtype=torch.float64), torch.tensor(original or sizes, dtype=torch.float64),
                         torch.tensor(protected or [False] * len(sizes)))


def test_segments_cover_the_context(tokenizer):
    count = lambda t: len(tokenizer(t)["input_ids"])
    for text in (CTX, "no end", "a\n\n\nb. c?d!  e\n" * 40, "v1.2.3 ... x" * 50):
        b = fdhc.split_segments(text, count)
        assert b[0][0] == 0 and b[-1][1] == len(text) and all(x[1] == y[0] for x, y in zip(b, b[1:]))
    assert len(fdhc.split_segments(CTX, count)) > 5


def test_importance_uses_question_and_entities():
    text = "the cat sat. " * 3 + "Zone 3 has HOST-3 with 9 MB."
    imp, _ = fdhc.context_importance(text, [(0, 39), (39, len(text))], "Which HOST is in zone 3?", lambda t: len(t.split()))
    assert imp[0] == 0 and imp[1] == pytest.approx(0.40 + 0.25)


def test_entity_words():
    text = "The Ozalj castle, in 1577, was (Waldrada's) home. In it"
    mask = fdhc.entity_mask(text)
    assert [w for w in text.split() if mask[text.index(w)]] == ["Ozalj", "1577,", "(Waldrada's)"]


def test_targets_fit_the_budget_and_follow_importance():
    s = segs([20, 300, 300, 300, 30], [0.4, 0.1, 0.6, 0.3, 0.7], protected=[True, False, False, False, True])
    t = fdhc.targets(s, 200)
    assert t[0] == 20 and t[4] == 30 and 195 <= t.sum() <= 200 and t[2] > t[3] > t[1] > 0
    assert torch.equal(fdhc.targets(s, 5000), torch.tensor([20, 300, 300, 300, 30.0], dtype=torch.float64))
    big = segs([150, 300], [0.4, 0.1], protected=[True, False])
    assert fdhc.targets(big, 200)[0] < 150  # instructions may not take over the cache


def test_reallocation_moves_slots_from_low_to_high_importance():
    s = segs([100, 100, 32], [0.1, 0.65, 0.75], protected=[False, False, True])
    scores = torch.cat([torch.linspace(2, 1, 100), torch.linspace(0.1, 0.9, 100)]).repeat(2, 1)
    kept = torch.cat([torch.arange(64), torch.arange(200, 232)]).repeat(2, 1)  # SnapKV took segment 0 only
    new, before, after, moved = fdhc.reallocate(scores, kept, 232, 32, s)
    assert new.shape == kept.shape and (new.diff(dim=-1) > 0).all() and (moved > 0).all()
    got = torch.bincount(s.token_segment[new[0]], minlength=3)
    assert got[1] == fdhc.targets(s, 96)[1] and got.sum() == 96 and got[2] == 32
    assert before[0, 1] == pytest.approx(0.65) and after[0, 1] == 0
    assert set(new[0].tolist()) >= set(range(int(got[0]))) | set(range(200 - int(got[1]), 232))  # best scores in each


def test_instructions_never_give_slots_up():
    s = segs([100, 100, 32], [0.35, 0.65, 0.75], protected=[True, False, True])  # instructions longer than their target
    kept = torch.cat([torch.arange(64), torch.arange(200, 232)])[None]
    new, _, _, moved = fdhc.reallocate(torch.linspace(2, 1, 200)[None], kept, 232, 32, s)
    assert torch.equal(new, kept) and moved == 0


def test_no_risk_means_exactly_snapkv():
    s = segs([100, 100, 32], [0.1, 0.1, 0.75], protected=[False, False, True])
    scores = torch.rand(3, 200, generator=torch.Generator().manual_seed(0))
    kept = torch.cat([scores.topk(64).indices, torch.arange(200, 232).expand(3, 32)], -1).sort(-1).values
    new, _, _, moved = fdhc.reallocate(scores, kept, 232, 32, s)
    assert torch.equal(new, kept) and not moved.any()


def test_random_reallocations_keep_budget_and_window():
    g = torch.Generator().manual_seed(1)
    for _ in range(50):
        k = int(torch.randint(2, 12, (1,), generator=g))
        sizes = torch.randint(5, 80, (k,), generator=g).tolist() + [40]
        n = sum(sizes)
        b = int(torch.randint(33, n, (1,), generator=g))
        s = segs(sizes, (torch.rand(k + 1, generator=g) * 0.75).tolist(), [x * 2 for x in sizes], [True] + [False] * (k - 1) + [True])
        scores = torch.rand(4, n - 32, generator=g) ** 4
        kept = torch.cat([scores.topk(b - 32).indices, torch.arange(n - 32, n).expand(4, 32)], -1).sort(-1).values
        new, before, after, _ = fdhc.reallocate(scores, kept, n, 32, s)
        assert new.shape == kept.shape and (new.diff(dim=-1) > 0).all() and torch.equal(new[:, -32:], kept[:, -32:])
        assert (after.amax(-1) <= before.amax(-1).clamp_min(fdhc.RISK_THRESHOLD) + 1e-9).all()


def test_recovery_restores_entities_without_a_longer_prompt(tokenizer):
    count = lambda t: len(tokenizer(t, add_special_tokens=False)["input_ids"])
    s1 = FakeLingua().compress(CTX, 0.6)
    b, loc = fdhc.split_segments(CTX, count), fdhc.locate_words(CTX, s1.words)
    assert all(CTX[p:].startswith(t[1:]) for p, (t, _, _) in zip(loc, s1.words))
    imp, risk = [0.1] * len(b), [0.0] * len(b)
    imp[2], risk[2] = 0.6, 0.5
    new, info = fdhc.recover(s1, CTX, b, loc, imp, risk, count, align_kept_words)
    assert info["words_restored"] > 0 and info["words_removed"] > 0 and count(new.text) <= count(s1.text)
    changed = [(i, k2) for i, ((_, _, k1), (_, _, k2)) in enumerate(zip(s1.words, new.words)) if k1 != k2]
    a, z = b[2]
    assert all((a <= loc[i] < z) == k for i, k in changed)  # added only at risk, removed only elsewhere
    same, info = fdhc.recover(s1, CTX, b, loc, imp, [0.0] * len(b), count, align_kept_words)
    assert same is s1 and info["words_restored"] == 0


def test_word_location_raises_on_wrong_text():
    with pytest.raises(ValueError, match="not found"):
        fdhc.locate_words("abc def", [("\u2581zzz", 0.5, True)] * 5)


def test_pipeline(model, tokenizer):
    L = FakeLingua()
    d, k, s, f = (run_condition(c, ITEM, model, tokenizer, L, max_new_tokens=4) for c in (DEC, KV, SHUF, FULL))
    assert d.fdhc is None and d.prompt == k.prompt == s.prompt  # kv differs from decoupled in the kept entries only
    assert k.generation.kept_prompt_tokens == f.generation.kept_prompt_tokens == d.generation.kept_prompt_tokens == 400
    assert k.fdhc["slots_moved_per_head"] > 0 and k.generation.kept_indices_sha256 != d.generation.kept_indices_sha256
    assert 0 <= k.fdhc["slots_to_instructions_per_head"] <= k.fdhc["slots_moved_per_head"]
    assert s.generation.kept_indices_sha256 != k.generation.kept_indices_sha256
    assert f.fdhc["words_restored"] > 0 and len(f.prompt.input_ids) <= len(d.prompt.input_ids)
    assert "HOST" in f.stage1.text and f.stage1.text.count("HOST") > d.stage1.text.count("HOST")


def test_token_segments_match_the_words(model, tokenizer):
    from tcc.pipeline import _FDHCPlan, build_prompt
    s1 = FakeLingua().compress(CTX, 0.6)
    plan, p = _FDHCPlan(ITEM, s1, tokenizer), build_prompt(tokenizer, "musique", s1.text, ITEM.question)
    seg = plan.segments(p, s1)
    for i in range(1, len(plan.bounds) + 1):
        part = "".join(p.text[p.offsets[t][0] : p.offsets[t][1]] for t in (seg.token_segment == i).nonzero()[:, 0].tolist())
        a, b = plan.bounds[i - 1]
        want = [t[1:] for (t, _, k), q in zip(s1.words, plan.locations) if k and a <= q < b]
        assert part.split() == want
    assert p.text[: p.offsets[int((seg.token_segment == 0).sum())][0]].strip() == p.text[: p.context_start].strip()


def test_gold_and_grouping(model, tokenizer):
    L = FakeLingua()
    skip = {"stage1_ms", "ttft_ms", "evict_ms", "decode_ms", "timestamp_utc", "conditions_sharing_prefill"}
    clean = lambda r: {k: v for k, v in r.items() if k not in skip}
    for c, got in zip((DEC, KV, SHUF), make_rows([DEC, KV, SHUF], ITEM, ["a"], model, tokenizer, L, 4)):
        assert clean(got) == clean(make_row(c, ITEM, ["a"], model, tokenizer, L, 4))
    a, b = (make_row(FULL, ITEM, [g], model, tokenizer, L, 4) for g in ("HOST-3", "something else"))
    for key in ("prompt_sha256", "kept_indices_sha256", "token_ids", "fdhc"):
        assert a[key] == b[key]
    with pytest.raises(ValueError, match="share Stage 1"):
        run_group([DEC, FULL], ITEM, model, tokenizer, L)


def test_short_prompt_is_left_alone(model, tokenizer):
    c = dataclasses.replace(FULL, kv_budget=5000)
    out = run_condition(c, ITEM, model, tokenizer, FakeLingua(), max_new_tokens=4)
    assert out.generation.kept_prompt_tokens == out.generation.prompt_tokens and out.fdhc["words_restored"] == 0


def test_invalid_conditions():
    for bad in (dict(fdhc="kv"), {**C, "fdhc": "x"}, {**C, "stage1": "ecahc", "fdhc": "kv"},
                {**C, "fdhc": "kv", "gamma": 0.2, "prior": "stage1"}, {**C, "fdhc": "kv", "evictor": "h2o"}):
        with pytest.raises(ValueError):
            Condition("x", **bad)
