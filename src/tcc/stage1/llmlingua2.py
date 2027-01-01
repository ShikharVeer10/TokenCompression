"""LLMLingua-2 via the official library, also exposing its keep-probabilities.

Compression is the library's own. We only observe two private methods to
record each word and its mean token keep-probability, then locate the kept
words in the compressed text. Any mismatch raises.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from tcc.stage1.types import ScoredSpan, Stage1Result

MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
REVISION = "ebaba9b0e874dadd3003ffcff828e4397e568089"
_WSEP, _LSEP = "\x1f", "\x1e"


def align_kept_words(text: str, kept: Sequence[Tuple[str, float]]) -> Tuple[ScoredSpan, ...]:
    """Find kept words in order; only whitespace may lie between them."""
    spans: List[ScoredSpan] = []
    cur = 0
    for word, score in kept:
        word = word.replace("\u2581", " ").strip()
        if not word:
            continue
        at = text.find(word, cur)
        if at < 0 or text[cur:at].strip():
            raise ValueError(f"Cannot align kept word {word!r} near offset {cur}")
        spans.append(ScoredSpan(at, at + len(word), float(score)))
        cur = at + len(word)
    if text[cur:].strip():
        raise ValueError("Compressed text has content that matches no kept word")
    return tuple(spans)


class LLMLingua2:
    def __init__(self, device: str, model: str = MODEL, revision: str | None = REVISION):
        from llmlingua import PromptCompressor

        words: List[str] = []
        probs: List[float] = []

        class Recorder(PromptCompressor):
            def _PromptCompressor__merge_token_to_word(self, *a, **k):
                out = super()._PromptCompressor__merge_token_to_word(*a, **k)
                words.extend(out[0])
                return out

            def _PromptCompressor__token_prob_to_word_prob(self, *a, **k):
                out = super()._PromptCompressor__token_prob_to_word_prob(*a, **k)
                probs.extend(float(p) for p in out)
                return out

        cfg = {"trust_remote_code": False}
        if revision:
            cfg["revision"] = revision
        self._words, self._probs = words, probs
        self._pc = Recorder(model_name=model, use_llmlingua2=True, device_map=device, model_config=cfg)

    def compress(self, context: str, rate: float) -> Stage1Result:
        if not 0.0 < rate < 1.0:
            raise ValueError("LLMLingua-2 rate must be in (0, 1)")
        self._words.clear()
        self._probs.clear()
        res = self._pc.compress_prompt_llmlingua2(
            [context], rate=rate, return_word_label=True, word_sep=_WSEP, label_sep=_LSEP
        )
        labels = [int(x.rsplit(_LSEP, 1)[1]) for x in res["fn_labeled_original_prompt"].split(_WSEP)]
        if not len(labels) == len(self._words) == len(self._probs):
            raise RuntimeError("LLMLingua-2 internals changed: word, probability and label counts differ")
        kept = [(w, p) for w, p, keep in zip(self._words, self._probs, labels) if keep]
        text = res["compressed_prompt"]
        return Stage1Result(text, align_kept_words(text, kept))
