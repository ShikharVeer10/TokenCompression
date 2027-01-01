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
| The uncompressed baseline works | `scripts/diagnose_baseline.py` | Works on 3 demo prompts and 6 LongBench examples; larger run PENDING |
| Coupling preserves answers better than decoupled stages at equal KV budget | `docs/PILOT_RESULTS.md` | Not supported: the pilot's pre-set rule gave STOP |
| ECA-HC is a new method | `docs/NOVELTY.md` | No: close published methods exist |
| Any latency or memory benefit | not run | PENDING GPU |

Known limits: eviction happens after prefill, so it does not lower peak prefill memory. Bayes-KV is a
prior-weighted heuristic, not a Bayesian posterior. Eviction is per KV head; official SnapKV evicts per query head.
