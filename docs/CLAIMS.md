# Paper Claims vs. Evidence Map (`docs/CLAIMS.md`)

> Terminology: **No FDHC / CSCF controller exists.** The system consists of:
> - **Stage 1**: `ECA-HC` (query-aware, coverage/redundancy-aware extractive selection) and/or `LLMLingua-2`
> - **Stage 2**: `SnapKV` (real `Q_obs @ K^T` attention) or `Bayes-KV` (`(s_norm + eps)^(1-gamma) * P^gamma`)

| Claim | Table / Figure | Script | Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| "FDHC adaptive controller improves F1 and latency" | — | — | Removed (D5) | **REMOVED** (no controller exists) |
| "Proposed method achieves 0.885 F1 / 0.812 ROUGE-L / 0.950 entity recall" | — | Cell 43 (deleted) | D1 | **REMOVED** (hardcoded constants) |
| "Fallback benchmark F1=0.56 / KV=38.39 MB" | — | Cell 31 (deleted) | D2 | **REMOVED** (fabricated fallback) |
| "Bayes-KV at gamma=0 equals SnapKV exactly" | Unit test | `tests/test_tcc_core.py` | `bayes_kv_gamma_zero_identity` | **PASS (CPU unit test)** |
| "SnapKV computes real `Q_obs @ K^T` softmax with GQA pooling" | Unit test | `src/tcc/stage2/snapkv.py` | `snapkv_reference_overlap` | **PASS (code fixed; GPU ref cross-check pending)** |
| "Measured KV bytes match analytic formula when uncompressed" | Unit test | `src/tcc/stage2/kv_memory.py` | `kv_memory` sanity | **PASS (CPU unit test)** |
| "Relative task score >= 0.95 of full prompt at 50% budget on LongBench" | TBD | `scripts/run_benchmark.py` (GPU) | `relative_task_score_at_50pct` | **PENDING GPU RUN** |
| "Latency / TTFT / peak VRAM on Qwen2.5-7B & Llama-3.1-8B" | TBD | `scripts/run_benchmark.py` (GPU) | `warmup_discarded` | **PENDING GPU RUN** |

## Limitations to State in the Paper
- Post-prefill KV eviction does **not** reduce peak prefill VRAM.
- This workstation is CPU-only (`torch 2.14.1+cpu`, `cuda: False`); GPU benchmark numbers must be generated on a CUDA GPU (e.g. Colab T4/A100) with `code_path="gpu_real"` and full provenance.
- Any method or budget that fails `configs/gates.yaml` must be reported as failing.
