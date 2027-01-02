# Main run rules (written before any result)

**Question:** at the same final KV budget, does compressing the prompt before KV eviction change answer quality, compared
with eviction alone, and does the choice of compressor matter?

**Setup:** `configs/main_qwen.yaml`, then the same settings on a second model with `configs/main_llama.yaml`. All
unused questions of four LongBench QA datasets: QASPER 180, HotpotQA 180, MultiFieldQA-en 130 and MuSiQue 180 (670 in
total), 22 conditions. 60 pilot questions and 20 random MuSiQue questions are set aside for GPU
checks. Retention 0.6 and gamma 0.2 are unchanged from the pilot.

**Measure:** official QA F1, paired by question, equal weight per dataset. Each model is analysed separately.

| Primary comparison (KV budget 512) | Tests |
|---|---|
| decoupled - snapkv | LLMLingua-2 before eviction |
| longllmlingua_snapkv - snapkv | LongLLMLingua before eviction |
| ecahc_snapkv - snapkv | ECA-HC before eviction |
| ecahc_snapkv - random_snapkv | whether ECA-HC beats picking sentences at random |
| coupled - decoupled | whether the pilot's negative result holds |
| fdhc - decoupled | whether FDHC's feedback improves the same two stages |
| fdhc - snapkv | whether FDHC beats eviction alone |

- Paired sign-flip test (10,000), Holm-corrected over these seven. "Better" or "worse" needs adjusted p < 0.05; anything
  else is "inconclusive". All seven are reported whatever happens.
- Everything else (budgets 256 and 1024, H2O, StreamingLLM, compression without eviction) is an interval with no claim.
- An example where any condition runs out of memory is left out everywhere, and the number is reported.
- Nothing may change after the first result: settings, questions, metric or comparisons.

**FDHC** (`src/tcc/fdhc.py`)
- Uses the weights and thresholds of the original design. None was tuned. Retention targets are scaled by one factor to
  fit the KV budget, because the original ones cannot all be met and would leave nothing to reallocate.
- Names and numbers count as entities, besides the original identifier patterns. Decided before any result, after seeing
  that the patterns alone almost never restored a word in pilot documents (no answers were looked at).
- `fdhc`: a first prefill finds segments at risk, removed entity words are put back (the prompt never grows), then KV slots
  are moved between segments. The extra prefill and recovery are counted in Stage 1 time.
- `fdhc_kv`: only moves KV slots, on exactly the same prompt as `decoupled`. `fdhc_shuffled` does the same with importance
  values permuted. If it scores the same as `fdhc_kv`, the importance score is not what helps.
- The shuffled control permutes context segments only. Instructions and question always count as important, so slots moved
  to them are the same idea in both; each row records them separately (`slots_to_instructions_per_head`).
- Original design, not claimed here: instructions are never compressed by Stage 1, but FDHC does not guarantee that all of
  their KV entries stay. Joint optimisation of the two budgets is not implemented.
- Each row records how often FDHC acted. If it rarely acts, that is reported as a finding.

**Baselines**
- H2O follows the official selection rule (half most recent, half most attended), applied once after prefill and per KV
  head. Its score takes extra time, which is charged to eviction, not to the prefill.
- StreamingLLM keeps the first 4 and the most recent prompt positions. Original positions are kept.
- LongLLMLingua uses the official library with its recommended settings, but a 0.5B scoring model instead of a 7B one,
  because both do not fit on a T4. This may weaken it and must be stated.

**Limits**
- All four datasets come from LongBench. HotpotQA and MuSiQue are both multi-step questions over Wikipedia passages.
- The pilot suggested some comparisons. Its 60 questions are excluded, but 18 new questions use the same documents as
  pilot questions. No setting was tuned on the pilot.
- Some questions share a document, so they are not fully independent.
- ECA-HC, LongLLMLingua and FDHC read the question; LLMLingua-2 does not.
- Conditions with the same prompt share one prefill, so they report the same time to first token and the peak memory of
  the whole group. Answers are the same as in separate runs (`tests/test_generate.py`, `tests/test_pipeline.py`).
