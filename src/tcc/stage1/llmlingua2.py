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
        words = tuple((w, p, bool(k)) for w, p, k in zip(self._words, self._probs, labels))
        return Stage1Result(text, align_kept_words(text, kept), words)


LONG_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LONG_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def split_passages(context: str, count_tokens, min_tokens: int = 200) -> List[str]:
    """Merge consecutive non-empty lines into passages of at least min_tokens; text is not changed."""
    out: List[str] = []
    cur, size = [], 0
    for line in context.split("\n"):
        if not line.strip():
            continue
        cur.append(line)
        size += count_tokens(line)
        if size >= min_tokens:
            out.append("\n".join(cur))
            cur, size = [], 0
    if cur:
        out.append("\n".join(cur))
    return out


class LongLLMLingua:
    """Question-aware LongLLMLingua from the official library, with the settings its README recommends.

    Two differences from the paper: the scoring model is small (the 7B one does not fit beside the target model on a
    T4), and get_ppl converts between the library's tuple cache and the cache class that transformers 5 requires.
    """

    def __init__(self, device: str, model: str = LONG_MODEL, revision: str | None = LONG_REVISION):
        import torch
        from llmlingua import PromptCompressor
        from transformers import DynamicCache

        class Compressor(PromptCompressor):
            def get_ppl(self, *a, past_key_values=None, return_kv=False, **k):
                if past_key_values is not None:
                    past_key_values = _TupleCache(past_key_values)
                out = super().get_ppl(*a, past_key_values=past_key_values, return_kv=return_kv, **k)
                if not return_kv:
                    return out
                return out[0], [(layer.keys, layer.values) for layer in out[1].layers]

        class _TupleCache(DynamicCache):
            def __init__(self, pairs):
                super().__init__()
                for i, (key, value) in enumerate(pairs):
                    self.update(key, value, i)

            def __getitem__(self, i):  # the library reads past_key_values[0][0].shape
                return self.layers[i].keys, self.layers[i].values

        cfg = {"trust_remote_code": False, "torch_dtype": torch.float16 if "cuda" in device else torch.float32}
        if revision:
            cfg["revision"] = revision
        self._pc = Compressor(model_name=model, device_map=device, model_config=cfg)

    def compress(self, context: str, question: str, rate: float) -> Stage1Result:
        if not 0.0 < rate < 1.0:
            raise ValueError("LongLLMLingua rate must be in (0, 1)")
        if not question.strip():
            raise ValueError("LongLLMLingua needs a question")
        count = self._pc.get_token_length
        res = self._pc.compress_prompt(
            split_passages(context, count), question=question, target_token=rate * count(context),
            condition_in_question="after_condition", reorder_context="sort", dynamic_context_compression_ratio=0.3,
            condition_compare=True, context_budget="+100", rank_method="longllmlingua", concate_question=False)
        text = res["compressed_prompt"]
        if not text.strip():
            raise RuntimeError("LongLLMLingua returned no text")
        return Stage1Result(text)
