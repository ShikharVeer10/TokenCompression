# Is ECA-HC new? (checked 2 January 2027)

**No, not as a method.** ECA-HC greedily picks sentences by question overlap, entity count, word coverage and a
redundancy penalty under a token budget. Each part, and close combinations of them, are already published.

| Paper (opened and read in part) | What it already does |
|---|---|
| Xu et al., CORE, arXiv:2606.20571 | Question-aware sentence selection using entities, under a hard token budget. Tests include HotpotQA, Qasper and MultiFieldQA with Qwen2.5-7B |
| Zhou et al., "From Similarity to Structure", arXiv:2604.23277 | Training-free greedy sentence selection: relevance, topic coverage, redundancy control, strict budget |
| Mamo et al., SALT, arXiv:2607.17486 | Sentence selection that spreads the budget over themes; compared with SnapKV and LLMLingua-2 |
| Asante and Li, TopoCompress, arXiv:2608.30811 | Training-free span selection with dense and lexical question relevance; same three QA datasets as our pilot |
| Alla et al., BudgetMem, arXiv:2511.04919 | Training-free chunk selection using entity density and TF-IDF; compared with LLMLingua-2 |
| Li et al., AtFree, arXiv:2612.14279 | Trained span selection before prefill; compared with SnapKV, StreamingLLM and LongLLMLingua, and ablated against MMR |
| Jha et al., arXiv:2407.08892 | Shows extractive compression often beats token pruning on LongBench |

All are arXiv versions; peer-reviewed venues were not confirmed. "QAB-R" (ResearchGate) also looks close, but the page
could not be opened, so it must not be cited yet.

## What may still be open

SALT and AtFree compare text compression **against** KV eviction. SALT says the two can be composed. In a keyword search
of the full text of SALT, AtFree, TopoCompress and "From Similarity to Structure", and a read of CORE, no experiment
running both was found. Web searches for such a study also found none. This is absence of evidence, not proof: repeat the
search before submission.

## Proposed framing (needs approval)

An empirical study: **when does compressing the prompt before KV eviction help, compared with eviction alone, at the
same final KV budget?**

- ECA-HC is one simple baseline among several, not the contribution.
- The Bayes-KV pilot is a negative result (`docs/PILOT_RESULTS.md`).
- "Extractive beats token pruning" is already known and cannot be the headline.
- Needed: LLMLingua-2, LongLLMLingua, BM25 and ECA-HC, each with and without at least two eviction methods, over several
  KV budgets and retentions, on two models, with the 60 pilot examples excluded.
