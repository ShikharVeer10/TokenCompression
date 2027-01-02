# Claims and evidence

The only experimental result is the 60-example pilot (`docs/PILOT_RESULTS.md`). Full experiments are **PENDING**.

| Claim | Evidence | Status |
|---|---|---|
| SnapKV scoring selects the same entries as the official code (one query head per KV head) | `tests/test_stage2.py` | Passes on CPU, synthetic tensors |
| Captured queries reproduce the model's own attention | `tests/test_generate.py` | Passes on CPU, tiny random Qwen2 and Llama |
| Our loop equals `model.generate()` without compression | `tests/test_generate.py` | Passes on CPU, tiny models; 7B matches on 3 demo prompts (Colab T4, fp16 SDPA) |
| Gamma 0 equals SnapKV; budget is never exceeded; positions are correct after eviction | `tests/test_generate.py` | Passes on CPU, tiny models |
| Reference answers cannot affect inference | `tests/test_pipeline.py` | Passes on CPU |
| Scorer equals official LongBench QA F1 and ROUGE-L | `tests/test_eval.py` | Passes |
| The uncompressed baseline works | `scripts/diagnose_baseline.py` | Works on 3 demo prompts, 6 LongBench examples and all 60 pilot examples (answers still need a human read, `docs/MANUAL_CHECK.md`) |
| FDHC keeps the KV budget exactly, never lengthens the prompt, and equals SnapKV when nothing is at risk | `tests/test_fdhc.py` | Passes on CPU, tiny models |
| FDHC improves answers | `docs/MAIN_RUN.md` | **PENDING**: no GPU result |
| Coupling preserves answers better than decoupled stages at equal KV budget | `docs/PILOT_RESULTS.md` | Not supported: the pilot's pre-set rule gave STOP |
| ECA-HC is a new method | `docs/NOVELTY.md` | No: close published methods exist |
| Saved pilot answers, scores and prompts are accurate | `verify_results.py --rebuild` | Passes: all 480 rows. LLMLingua-2 prompts are not rebuilt (needs that model) |
| Smaller final KV cache; shorter prefill with Stage 1 | `docs/PILOT_RESULTS.md` | Measured on one T4, one timed run per row; only the `full` condition was warmed up |

Known limits: eviction happens after prefill, so it does not lower peak prefill memory. Bayes-KV is a
prior-weighted heuristic, not a Bayesian posterior. Eviction is per KV head; official SnapKV evicts per query head.

## Acceptance gates on the pilot

Printed by `verify_results.py`. Thresholds were not changed.

| Gate | Result | Meaning |
|---|---|---|
| Retention within 0.02 of target | FAIL | LLMLingua-2 misses it on 5 of 60 examples, repeated in each of its 4 conditions |
| Repeated sentences within a document at most 1% | FAIL | 23 of 60 original LongBench documents contain more; they were not altered |
| Warm-up for every condition | FAIL | Only `full` was warmed up. Fixed in `run_benchmark.py` for future runs; affects timings, not answers |
| Eviction happened; provenance complete | PASS | |
| Score at 50% prompt budget | Not tested | The pilot used 60% |

## Still open (need a GPU run or a decision)

- One model, one KV budget, one retention, one gamma, 60 questions.
- H2O, StreamingLLM, LongLLMLingua, FDHC and the MuSiQue dataset are implemented and tested on CPU, but have no GPU results yet (`docs/MAIN_RUN.md`).
- SnapKV index overlap with the official code is checked on synthetic tensors only.
- Kept cache positions are stored as a hash, so the size of the change caused by coupling is unknown.
- No licence file: the authors must choose one.
