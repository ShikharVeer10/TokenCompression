import pytest

from tcc.stage1 import (ECAHCConfig, extract_entities, ecahc_compress, random_sentence_drop, truncate_first_k,
                        truncate_last_k)
from tcc.stage1.llmlingua2 import align_kept_words


def ws(t):
    return len(t.split())


DOCS = {
    "normal": " ".join(f"Sentence {i} covers topic {i % 5} at {i * 10} MB." for i in range(40)),
    "long_sentence": "error code " + "alpha " * 200 + ". Short one. Short two.",
    "only_long": "word " * 300,
}


@pytest.mark.parametrize("doc", DOCS.values(), ids=DOCS)
@pytest.mark.parametrize("ratio", [0.05, 0.3, 0.5, 1.0])
def test_stage1_budget_is_hard(doc, ratio):
    budget = max(1, int(ws(doc) * ratio))
    res, meta = ecahc_compress(doc, "error topic 3", ws, ECAHCConfig(target_ratio=ratio))
    texts = [res.text, *(f(doc, ratio, ws)[0] for f in (truncate_first_k, truncate_last_k, random_sentence_drop))]
    for t in texts:
        assert 0 < ws(t) <= budget
    assert meta["compressed_tokens"] == ws(res.text)
    for s in res.spans:
        assert 0 <= s.score <= 1 and res.text[s.start:s.end].strip()


def test_ecahc_drops_duplicates_and_keeps_order():
    para = " ".join(f"Fact {i} is that node {i} has value {i * 7}." for i in range(5))
    res, meta = ecahc_compress(" ".join([para] * 4), "node 3 value", ws, ECAHCConfig(target_ratio=0.5))
    s = meta["selected_sentences"]
    assert len(s) == len(set(s)) == 5 and res.text == para


def test_ecahc_ablation_flags_change_selection():
    only_query = dict(target_ratio=0.1, use_coverage=False, use_redundancy=False, use_entities=False)
    doc = " ".join(f"Item {i} has latency {i} ms near zone {'east' if i == 30 else 'west'}." for i in range(40))
    full = ecahc_compress(doc, "east zone", ws, ECAHCConfig(**only_query))[0].text
    off = ecahc_compress(doc, "east zone", ws, ECAHCConfig(**only_query, use_query=False))[0].text
    assert "Item 30" in full and "Item 30" not in off


def test_entities():
    kinds = {e.kind for e in extract_entities("10.0.0.42 2026-12-19T10:20:30Z 0xDEAD $120.50 256 MB RFC-7231")}
    assert {"ipv4", "iso_timestamp", "hex", "currency", "number_unit", "alnum_id"} <= kinds
    assert extract_entities("the network income was included in the audit") == []


def test_align_kept_words():
    spans = align_kept_words("The cat's hat.", [("\u2581The", 0.9), ("\u2581cat's", 0.8), ("\u2581hat", 0.7), (".", 0.6)])
    assert [(s.start, s.end, s.score) for s in spans] == [(0, 3, 0.9), (4, 9, 0.8), (10, 13, 0.7), (13, 14, 0.6)]
    for bad in ([("dog", 1.0)], [("The", 1.0)]):
        with pytest.raises(ValueError):
            align_kept_words("The cat", bad)
