"""FDHC: feedback between prompt compression and KV eviction at the level of prompt segments.

Importance  S = 0.40 relevance + 0.35 instruction + 0.25 evidence
Coverage    C = (tokens left by Stage 1 / original tokens) * (entries kept by Stage 2 / tokens left by Stage 1)
Wanted      tau = clip(0.5 + 0.3 (S - 0.5), 0.20, 0.85)
Risk        R = S * deficit

These are the formulas and constants of the original design; none was tuned. One change was needed to make them usable:
tau alone asks for far more entries than a small KV budget holds, so every segment would be in deficit and none could
give anything up. All targets are therefore scaled by one factor so that they add up to the budget, and the deficit is
relative: max(0, 1 - C / target).
Evidence counts entity words: matches of the identifier patterns, plus names and numbers, because the patterns alone
(written for logs) find almost nothing in ordinary text. This was decided before any FDHC result existed.

Actions when the risk of a segment reaches the threshold:
  reallocate: move KV slots from low-importance segments above their target to segments at risk, per layer and KV head.
  recover: put entity words that Stage 1 removed from segments at risk back into the prompt, and remove at least as many
           tokens from low-importance segments. This needs a second prefill.
The KV budget never changes and the prompt never grows. Nothing here sees a reference answer.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

from tcc.stage1.entities import extract_entities
from tcc.stage1.types import CountTokens, Stage1Result

MODES = ("full", "kv", "kv_shuffled")  # kv: reallocation only; kv_shuffled: control with importance values permuted
W_RELEVANCE, W_INSTRUCTION, W_EVIDENCE = 0.40, 0.35, 0.25
TAU_BASE, TAU_MIN, TAU_MAX = 0.50, 0.20, 0.85
RISK_THRESHOLD = 0.25
DONOR_MAX_IMPORTANCE = 0.40
SEGMENT_TOKENS = 128
_UNIT = re.compile(r"[^\n.!?]*(?:[.!?]+(?=\s)|\n+|$|[.!?]+)\s*")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by did do does for from had has have how in is it its of on or that the their this to "
                  "was were what when where which who whom whose why will with".split())


@dataclass(frozen=True)
class Segments:
    """Segment 0 is everything before the context, the last one everything after it (instructions and question)."""

    token_segment: torch.Tensor  # [prompt tokens], segment of each token
    importance: torch.Tensor  # [segments]
    original: torch.Tensor  # [segments], tokens before Stage 1
    protected: torch.Tensor  # [segments], instruction segments: never compressed, never lose KV slots to others


def split_segments(context: str, count_tokens: CountTokens, size: int = SEGMENT_TOKENS) -> List[Tuple[int, int]]:
    """Consecutive character ranges covering the context, made of whole sentences or lines, about `size` tokens each."""
    out, start, tokens = [], 0, 0
    for m in _UNIT.finditer(context):
        if m.end() == m.start():
            continue
        tokens += count_tokens(m.group())
        if tokens >= size:
            out.append((start, m.end()))
            start, tokens = m.end(), 0
    if start < len(context):
        out.append((start, len(context)))
    return out


def _terms(text: str) -> set:
    return set(_WORD.findall(text.lower())) - _STOP


def entity_mask(text: str) -> List[bool]:
    """True for each character inside an identifier, a number or a capitalised word that is not a function word."""
    mask = [False] * (len(text) + 1)
    for e in extract_entities(text):
        mask[e.start : e.end] = [True] * (e.end - e.start)
    for m in re.finditer(r"\S+", text):
        w = m.group().strip("\"'()[]{}<>,.;:!?")
        if w and w.lower() not in _STOP and (w[0].isupper() or any(c.isdigit() for c in w)):
            mask[m.start() : m.end()] = [True] * (m.end() - m.start())
    return mask


def context_importance(context: str, bounds, question: str, count_tokens: CountTokens) -> Tuple[List[float], List[int]]:
    """Importance and token count of each context segment. Context is never an instruction."""
    q = _terms(question)
    tokens = [max(1, count_tokens(context[a:b])) for a, b in bounds]
    mask = entity_mask(context)
    density = [sum(mask[a:b]) / (b - a) for a, b in bounds]
    top = max(density) or 1.0
    return [W_RELEVANCE * (len(_terms(context[a:b]) & q) / len(q) if q else 0.0) + W_EVIDENCE * d / top
            for (a, b), d in zip(bounds, density)], tokens


def locate_words(context: str, words: Sequence[Tuple[str, float, bool]], lookahead: int = 200) -> List[int]:
    """Start offset of each Stage 1 word in the original context. Words are in order; the tokenizer may have
    normalised a few characters, so an unmatched word takes the current position. Raises if many do not match."""
    out, cur, missed = [], 0, 0
    for text, _, _ in words:
        w = text.replace("\u2581", " ").strip()
        at = context.find(w, cur, cur + lookahead + len(w)) if w else cur
        if at < 0:
            missed += 1
            at = cur
        else:
            cur = at + len(w)
        out.append(min(at, len(context) - 1))
    if missed > 0.1 * len(words):
        raise ValueError(f"{missed} of {len(words)} Stage 1 words were not found in the context")
    return out


def _segment_of(bounds, pos: int) -> int:
    return bisect.bisect_right([a for a, _ in bounds], pos) - 1


def build_segments(prompt, stage1: Stage1Result, bounds, locations: Sequence[int], importance: Sequence[float],
                   original: Sequence[int], question: str, shuffle_seed: int | None = None) -> Segments:
    """Assign every prompt token to a segment through the Stage 1 words it came from."""
    kept = [i for i, (t, _, keep) in enumerate(stage1.words) if keep and t.replace("\u2581", " ").strip()]
    if len(kept) != len(stage1.spans):
        raise ValueError("Stage 1 words and spans do not match")
    starts = [a for a, _ in bounds]
    span_start = [s.start for s in stage1.spans]
    span_seg = [bisect.bisect_right(starts, locations[i]) - 1 for i in kept]
    lo, hi, last = prompt.context_start, prompt.context_start + len(stage1.text), len(bounds) + 1
    seg = []
    for a, b in prompt.offsets:
        if b <= lo or a < lo:
            seg.append(0)
        elif a >= hi:
            seg.append(last)
        else:  # a token may start with the space before its word, so look up its last character
            seg.append(1 + span_seg[max(0, bisect.bisect_right(span_start, max(a, b - 1) - lo) - 1)])
    values = list(importance)
    if shuffle_seed is not None:
        order = torch.randperm(len(values), generator=torch.Generator().manual_seed(shuffle_seed)).tolist()
        values = [values[i] for i in order]
    q = _terms(question)
    ends = [W_RELEVANCE * (len(_terms(t) & q) / len(q) if q else 0.0) + W_INSTRUCTION
            for t in (prompt.text[:lo], prompt.text[hi:])]
    return Segments(torch.tensor(seg), torch.tensor([ends[0], *values, ends[1]], dtype=torch.float64),
                    torch.tensor([seg.count(0), *original, seg.count(last)], dtype=torch.float64),
                    torch.tensor([True] + [False] * len(values) + [True]))


def targets(seg: Segments, budget: int) -> torch.Tensor:
    """Whole KV entries wanted per segment; they add up to at most the budget."""
    size = torch.bincount(seg.token_segment, minlength=len(seg.importance)).double()
    want = (TAU_BASE + 0.3 * (seg.importance - 0.5)).clamp(TAU_MIN, TAU_MAX) * seg.original
    fixed = seg.protected if size[seg.protected].sum() <= budget / 2 else torch.zeros_like(seg.protected)
    free = budget - size[fixed].sum()
    lo, hi = 0.0, float(budget) + 1.0  # every want is at least 0.2, so hi is enough to fill a non-empty segment
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if torch.minimum(size, mid * want)[~fixed].sum() <= free else (lo, mid)
    return torch.where(fixed, size, torch.minimum(size, lo * want)).floor()


def risks(kept: torch.Tensor, target: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    """kept: [heads, segments] entry counts."""
    return importance * (1 - kept / target.clamp_min(1)).clamp_min(0) * (target > 0)


def _apportion(total: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Split total[h] over segments in proportion to weight[h], in whole numbers, never above weight."""
    exact = total[:, None] * weight / weight.sum(-1, keepdim=True).clamp_min(1)
    out = exact.floor()
    left = (total - out.sum(-1)).round()
    rank = (exact - out).argsort(dim=-1, descending=True, stable=True).argsort(-1)
    return out + (rank < left[:, None])


def reallocate(scores: torch.Tensor, kept: torch.Tensor, n: int, window: int, seg: Segments):
    """Feedback step for one layer. scores: [heads, n - window] SnapKV scores; kept: [heads, budget] SnapKV's own choice.

    Returns new kept positions of the same shape, risk per head and segment before and after, and slots moved per head.
    """
    dev, count = scores.device, len(seg.importance)
    token_seg, imp = seg.token_segment.to(dev), seg.importance.to(dev)
    if len(token_seg) != n:
        raise ValueError("segments must cover every prompt token")
    heads, budget = kept.shape
    have = torch.zeros(heads, count, dtype=torch.float64, device=dev).scatter_add_(
        1, token_seg[kept], torch.ones_like(kept, dtype=torch.float64))
    target = targets(seg, budget).to(dev)
    risk = risks(have, target, imp)
    in_window = torch.bincount(token_seg[n - window :], minlength=count).double()
    need = torch.where(risk >= RISK_THRESHOLD, (target - have).clamp_min(0), 0.0)
    donor = (imp < DONOR_MAX_IMPORTANCE) & ~seg.protected.to(dev)  # instructions never give slots up
    spare = torch.where(donor, (have - torch.maximum(target, in_window)).clamp_min(0), 0.0)
    moved = torch.minimum(need.sum(-1), spare.sum(-1))
    quota = have + _apportion(moved, need) - _apportion(moved, spare)
    # Inside each segment keep the highest SnapKV scores; the window is always kept.
    full = torch.cat([scores.float(), torch.full((heads, window), float("inf"), device=dev)], -1)
    order = full.argsort(dim=-1, descending=True, stable=True)
    order = order.gather(-1, token_seg[order].argsort(dim=-1, stable=True))
    first = torch.bincount(token_seg, minlength=count).cumsum(0).roll(1)
    first[0] = 0
    place = torch.arange(n, device=dev) - first[token_seg[order]]
    chosen = place < quota.gather(-1, token_seg[order])
    if not (chosen.sum(-1) == budget).all():
        raise AssertionError("FDHC changed the KV budget")
    new = order[chosen].view(heads, budget).sort(-1).values
    return new, risk, risks(quota, target, imp), moved


def recover(stage1: Stage1Result, context: str, bounds, locations, importance, risk: Sequence[float],
            count_tokens: CountTokens, align) -> Tuple[Stage1Result, dict]:
    """Restore removed entity words of segments at risk; pay for them in low-importance segments.

    risk: one value per context segment. align: rebuilds spans from (word, score) pairs.
    """
    words = list(stage1.words)
    where = [_segment_of(bounds, p) for p in locations]
    entity = entity_mask(context)
    plain = [t.replace("\u2581", " ").strip() for t, _, _ in words]
    is_entity = [bool(w) and any(entity[p : p + len(w)]) for w, p in zip(plain, locations)]
    at_risk = {s for s, r in enumerate(risk) if r >= RISK_THRESHOLD}
    add = sorted((i for i, (_, _, keep) in enumerate(words) if not keep and is_entity[i] and where[i] in at_risk),
                 key=lambda i: (-risk[where[i]], i))
    pay, room = [], {}
    for i, (_, _, keep) in enumerate(words):
        if keep and plain[i]:
            room[where[i]] = room.get(where[i], 0) + 1
    room = {s: k // 2 for s, k in room.items()}  # a segment gives up at most half of its words
    for i in sorted((i for i, (_, _, keep) in enumerate(words) if keep and plain[i] and not is_entity[i]
                     and where[i] not in at_risk and importance[where[i]] < DONOR_MAX_IMPORTANCE),
                    key=lambda i: (importance[where[i]], words[i][1], i)):
        if room[where[i]] > 0:
            room[where[i]] -= 1
            pay.append(i)
    size, limit = lambda i: count_tokens(" " + plain[i]), count_tokens(stage1.text)
    added, paid, balance = [], 0, 0

    def flip(i, keep):
        words[i] = (words[i][0], words[i][1], keep)

    def build():
        text = "".join(t.replace("\u2581", " ") for t, _, keep in words if keep).strip()
        return Stage1Result(text, align(text, [(t, p) for t, p, keep in words if keep]), tuple(words))

    for i in add:
        cost = size(i)
        while balance < cost and paid < len(pay):
            flip(pay[paid], False)
            balance += size(pay[paid])
            paid += 1
        if balance < cost:
            break
        balance -= cost
        flip(i, True)
        added.append(i)
    info = {"segments_at_risk": len(at_risk), "words_restored": len(added), "words_removed": paid}
    if not added:
        return stage1, {**info, "words_removed": 0}
    out = build()
    while (excess := count_tokens(out.text) - limit) > 0:  # joining words can change the token count
        if paid < len(pay):
            while excess > 0 and paid < len(pay):
                flip(pay[paid], False)
                excess -= size(pay[paid])
                paid += 1
        elif added:
            flip(added.pop(), False)
        else:
            return stage1, {**info, "words_restored": 0, "words_removed": 0}
        out = build()
    return out, {**info, "words_restored": len(added), "words_removed": paid}
