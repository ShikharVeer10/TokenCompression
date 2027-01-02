"""Real llmlingua library and tokenizer with a tiny random classifier (downloads the tokenizer only)."""
import os

import pytest
import torch

pytest.importorskip("llmlingua")
if os.environ.get("TCC_NETWORK_TESTS") != "1":
    pytest.skip("set TCC_NETWORK_TESTS=1", allow_module_level=True)


def test_recorder_matches_library_output(tmp_path):
    from llmlingua import PromptCompressor
    from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaForTokenClassification

    from tcc.fdhc import locate_words
    from tcc.stage1.llmlingua2 import MODEL, REVISION, LLMLingua2

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    path = str(tmp_path / "tiny-xlm-roberta-large")
    torch.manual_seed(0)
    XLMRobertaForTokenClassification(XLMRobertaConfig(
        vocab_size=len(tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        max_position_embeddings=514, type_vocab_size=1, num_labels=2, pad_token_id=1)).save_pretrained(path)
    tok.save_pretrained(path)
    text = "\n".join(f"Dr. O'Neil's node-{i} (id #{i}) used 3.5% of $1,200; the café re-opened, didn't it?" for i in range(60))
    ours = LLMLingua2("cpu", path, None).compress(text, 0.5)
    lib = PromptCompressor(model_name=path, use_llmlingua2=True, device_map="cpu").compress_prompt_llmlingua2([text], rate=0.5)
    assert ours.text == lib["compressed_prompt"] and len(ours.text) < len(text)
    assert len(ours.spans) > 50 and all(0 < s.score < 1 for s in ours.spans)
    at = locate_words(text, ours.words)  # FDHC needs every word, kept or dropped, in its original place
    assert all(text.startswith(w.replace("\u2581", " ").strip(), p) for (w, _, _), p in zip(ours.words, at))
    assert sum(keep for *_, keep in ours.words) >= len(ours.spans) and not all(keep for *_, keep in ours.words)
    assert "".join(ours.text[s.start:s.end] for s in ours.spans) == "".join(ours.text.split())
