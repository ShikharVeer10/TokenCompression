# Main run rules (written before any result)

**Question:** at the same final KV budget, does compressing the prompt before KV eviction change answer quality, compared
with eviction alone, and does the choice of compressor matter?

**Setup:** `configs/main_qwen.yaml`, then the same settings on a second model with `configs/main_llama.yaml`. All 490
QASPER, HotpotQA and MultiFieldQA-en questions not used in the pilot, 19 conditions. Retention 0.6 and gamma 0.2 are
unchanged from the pilot.

**Measure:** official QA F1, paired by question, equal weight per dataset. Each model is analysed separately.

| Primary comparison (KV budget 512) | Tests |
|---|---|
| decoupled - snapkv | LLMLingua-2 before eviction |
| longllmlingua_snapkv - snapkv | LongLLMLingua before eviction |
| ecahc_snapkv - snapkv | ECA-HC before eviction |
| ecahc_snapkv - random_snapkv | whether ECA-HC beats picking sentences at random |
| coupled - decoupled | whether the pilot's negative result holds |

- Paired sign-flip test (10,000), Holm-corrected over these five. "Better" or "worse" needs adjusted p < 0.05; anything
  else is "inconclusive". All five are reported whatever happens.
- Everything else (budgets 256 and 1024, H2O, StreamingLLM, compression without eviction) is an interval with no claim.
- An example where any condition runs out of memory is left out everywhere, and the number is reported.
- Nothing may change after the first result: settings, questions, metric or comparisons.

**Baselines**
- H2O follows the official selection rule (half most recent, half most attended), applied once after prefill and per KV
  head. Its score takes extra time, which is charged to eviction, not to the prefill.
- StreamingLLM keeps the first 4 and the most recent prompt positions. Original positions are kept.
- LongLLMLingua uses the official library with its recommended settings, but a 0.5B scoring model instead of a 7B one,
  because both do not fit on a T4. This may weaken it and must be stated.

**Limits**
- The pilot suggested some comparisons. Its 60 questions are excluded, but 18 new questions use the same documents as
  pilot questions. No setting was tuned on the pilot.
- Some questions share a document, so they are not fully independent.
- ECA-HC and LongLLMLingua read the question; LLMLingua-2 does not.
- Conditions with the same prompt share one prefill, so they report the same time to first token and the peak memory of
  the whole group. Answers are the same as in separate runs (`tests/test_generate.py`, `tests/test_pipeline.py`).
