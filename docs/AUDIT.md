# Phase 0 audit

Audited: `origin/main` at `c191dda`, notebook `Token_Compression_Capstone_Master_Colab_FIXED.ipynb` (45 cells, 0-based).
Host: CPU only, no CUDA. Nothing here is a benchmark result; every GPU result is **PENDING**.
Numbers marked [S] were printed by `scripts/audit_repro.py` at commit `743d5e7`; that script tested the old code and was removed when Phase 1 replaced it. Other numbers are read or computed from saved notebook outputs.

**Conclusion: no saved result in this repository can be used in a paper.**

## Blockers

| ID | Verdict | Where | Evidence | Fix |
|---|---|---|---|---|
| B1 | Confirmed | cells 31, 35, 39, 41, 42, 44 | Execution count is null and outputs are empty in all six. Cell 32 loaded QASPER/HotpotQA/MultiFieldQA (5 each), but nothing was run on them. | Scripted benchmark writing `results/*.jsonl` |
| B2 | Confirmed | cells 32, 35 | `key_entities` comes from `query + answers[:1]` and is passed as `entity_tokens` only when Bayes-KV is on. Rows where this exposes strings found in the answer but not the query: QASPER 56/200, HotpotQA 4/200, MultiFieldQA-en 27/150 [S]. The benchmark was never run, so no saved number is contaminated. | Priors from Stage 1 only; leakage test |
| B3 | Confirmed | cells 2, 15, 35 | No segmentation, deficit, reallocation or recovery code is called. `FDHCConfig` and `SharedResourceBudget` are unused schemas. `use_fdhc` means LLMLingua-2 + additive entity boost, gamma 0.2. | Remove FDHC/CSCF |
| B4 | Confirmed | cell 19 | "Full" and "beta=0" have identical tuples and identical F1 (0.2759). "tau=0.5" is rate 0.50. "Reallocation" toggles the adaptive rate; "Recovery" toggles entity forcing. Input length also varies from 825 to 948 tokens between rows. | Delete; use the prior controls of Phase 3 |
| B5 | Confirmed | cell 13 | `obs_keys @ keys^T`, no queries, no softmax. The notebook never imports `tcc`. | One implementation in `src/tcc` |
| B6 | Confirmed, **likely cause found** | cells 6, 15 | See below | SDPA attention instead of eager |
| B7 | Confirmed, with a correction | cells 19, 23, 30, 37 | The ground-truth/285.0/0.6154/0.5882 branches are present but were **not taken** in the saved run (it ran on a T4). The +3.2 and +4.1 ms constants **are** included in the saved cell 19 latencies. The CPU branch would also hit an undefined or stale `ttft_ms`. Cell 23 has a dead simulation branch after a `raise`. Cell 30 was executed; cell 32 then replaced its invented samples. | Delete |

### B6: what is known
- Every scenario run generated exactly 96 tokens (baseline KV length = prompt + 95), i.e. it never stopped at EOS.
- This is not only verbosity. On the consensus scenario the baseline contains 0 of 6 key entities, although the context states each fact four times.
- Only the first 100 characters were stored, and no cell prints them, so the text cannot be recovered.
- **Decode-loop logic looks sound.** With a tiny random Qwen2 on CPU, cell 13's loop matched `model.generate()` in 16/16 prompts (8 without eviction, 8 with prompt <= budget). Caveat: transformers 5.22 here, 4.46 in Colab.
- EOS is configured correctly for Qwen2.5-7B-Instruct (151645 in the cached `config.json`).
- **Colab T4 run, 2027-01-01** (`scripts/diagnose_baseline.py --longbench 0`, same three prompts):

| Compute | Attention | Result | F1 |
|---|---|---|---|
| fp16 | eager (old setting) | non-finite logits on 3 of 3 | none |
| fp16 | SDPA | correct loop, stops at EOS | 0.643 / 0.765 / 0.791 |
| fp32 | SDPA | same three texts as fp16 SDPA | 0.643 / 0.765 / 0.791 |

- bf16 with SDPA also answers these three correctly, but on a T4 it took about 9 s to the first token, and a HotpotQA example (11,685 context tokens) ran out of memory in all five conditions. PyTorch's memory-efficient attention accepts only fp16 and fp32 on GPUs older than sm80 (`sdp_utils.cpp`, v2.14.1); a T4 is sm75. With fp16 and SDPA the same example completes (F1 1.0); so do the first two examples of each QA task, 6 of 6, with our loop equal to `model.generate()` each time (Colab T4, 2027-01-02).
- So fp16 with eager attention is broken, and fp16 with SDPA is not. The old notebook used fp16 with eager attention, no finite check and an older transformers version. That exact version was not rerun, so this is the likely cause, not a full reproduction.
- Checked on three prompts of about 1,200 tokens only. Longer prompts are checked by the pilot; the loop raises on non-finite logits.

## Major

| ID | Verdict | Evidence | Fix |
|---|---|---|---|
| M1 | Confirmed | All three contexts are exactly one paragraph x4 [S] | Demo only |
| M2 | Confirmed | 3 QMSum rows; contexts of 41,355 / 43,538 / 60,499 characters cut to 3,000 [S]; QA F1; `answers[0]`. QMSum has one reference per row, so `answers[0]` does no harm here, but it would on QASPER (145/200 rows have several). | Official prompts and metrics |
| M3 | Confirmed | KV, F1 and recall are identical on all 3. KV 38.17 and 34.34 MB are below the evicted size of 38.39 MB, so 2 of 3 had no eviction. | Report eviction rate |
| M4 | Confirmed, cause proven | `input` is empty in 200/200 gov_report rows [S]; cell 32 skips rows with an empty query. The official prompt uses only `{context}`. | Official prompt |
| M5 | Confirmed | Cell 35 prefills, then `generate()` prefills again and both are summed. SnapKV's extra prefill costs time and peak VRAM but is not in its reported latency (`ttft_ms` is overwritten), so the error is **biased against the baseline**. | One timed loop |
| M6 | Confirmed | `'{' was never closed`, line 71 [S]; the saved output is that SyntaxError | Delete |
| M7 | Confirmed, root cause found | A clean export fails at collection. `src/tcc/data/dedupe.py` exists on the author's disk, where 16/16 tests pass, but the local `.gitignore` rule `data/` hides it. `scripts/run_benchmark.py` does not exist. | Change the rule to `/data/`; commit the module |
| M8 | Confirmed | Gold answers score 0.667 / 0.500 / 0.833 entity recall [S] | Drop the metric |
| M9 | Confirmed; worse than stated | Mean 13,158 ms vs 7,778 ms. Without the warm-up-affected first scenario: 12,193 vs 6,122 ms. | GPU and CPU Stage 1 timing |
| M10 | Confirmed | Cell 15 has one run; cell 17 has two greedy trials | Paired per-example statistics |
| M11 | Confirmed | "Optimal (gamma=0.2)" is hardcoded. F1 is 0.2759 at 0.2 and 0.3448 at 0.1 and 0.3, on one example. | Delete figure |
| M12 | Confirmed | Matches `audit`, `failed`, `included`, `income`, `network`, `status` [S] | Use the `tcc` extractor |
| M13 | Resolved: real paper, **misstated claim** | Likely source: Chen et al., *The Pitfalls of KV Cache Compression*, ACL 2026, pp. 41530-41553, https://aclanthology.org/2026.acl-long.1926/ . The abstract page supports "some instructions degrade faster". It does not mention negative constraints, and nothing here supports the "100% compliance" guarantee. | Delete cell 2 text; read the full paper before citing |

## Package

| ID | Verdict | Evidence | Fix |
|---|---|---|---|
| P1 | Confirmed | Official code applies softmax over **all** keys with a causal mask inside the window, sums over the window, pools with zero padding counted, and has no sink. Ours normalises over candidates only, so queries that attend mostly to the window are over-weighted. Mean index overlap on synthetic tensors: 0.957 and 0.688 at two logit scales; the gate needs 0.99 [S]. Official SnapKV expands KV heads and evicts per query head; per-KV-head eviction is our adaptation and must be stated. RoPE is applied before scoring there; our function does not document or check it, and no query-capture code exists. | Match official scoring; test against it |
| P2 | Confirmed | 203 tokens kept with a budget of 20; 10 sentences kept of which 5 unique [S]. First-k, last-k and random share the `and kept` / `and chosen` overrun. | Enforce budget; drop duplicates |
| P3 | Confirmed | README names `Token_Compression_Capstone_Final.ipynb` and the BERT-base checkpoint (code uses XLM-R large) and says "during decoding" | Rewrite |

## Found in addition

| ID | Severity | Finding |
|---|---|---|
| N1 | Blocker | **Coupled and decoupled use different Stage 1 text in cell 35**: entity forcing is on only for the proposed method. The comparison would be confounded even without the leak. |
| N2 | Blocker | Three different "Bayes-KV" definitions: notebook (z-score + additive boost), package (power formula), cell 2 (segment scores). |
| N3 | Blocker | `Token_Compression_Research_Paper.tex` (local, untracked) reports F1 0.6154, the same value as the cell 19 fallback constant, and says ablations "confirm" the method. The value also appears in `downloaded_colab.ipynb`. Its origin is unproven; do not use this draft. |
| N4 | Major | Saved outputs may not come from the saved code. Gamma 0.4, 0.6 and 1.0 give identical F1, as expected from the older clamp `min(gamma, 0.4)`, which cell 13 no longer has. |
| N5 | Major | Budget mislabelled: figures say B=512, the code uses 607, and tables show 702 (607 + 95 generated). |
| N6 | Major | Nominal retention 0.6 gives about 0.76-0.82 of prompt tokens in cell 15, because of the adaptive rate and forced entities. |
| N7 | Major | Cell 17 assigns LLMLingua-2 latency (6,766 ms) to the **uncompressed** row. |
| N8 | Major | `rouge_l_f1` does not match LongBench's scorer: `"The cat, sat."` vs `"a cat sat"` gives 1.0 vs 0.333. `qa_f1_score` agrees except that empty vs empty gives 1.0 instead of 0 [S]. Cell 35 uses a third normaliser that keeps articles. |
| N9 | Major | `docs/CLAIMS.md` marks SnapKV fidelity as PASS, but no test compares it with official code, and by P1 it fails on synthetic tensors. |
| N10 | Major | The local `phase2_split_manifest.json` takes its development set from the LongBench **test** pool. This conflicts with the rule to tune only on source train/validation data. |
| N11 | Major | Timings in cells 13-19 have no CUDA synchronisation or discarded warm-up. |
| N12 | Minor | The gate `eviction_triggered` fails any Stage 2 row with no eviction, but short prompts are legitimate. Proposed: report the share, and change the gate **before** any test run. Needs approval. |
| N13 | Minor | LongBench is downloaded from unpinned `main`; `trust_remote_code=True` is not needed. |

## Confirmed externally
- RULER repository README lists Llama-3.1-8B at 95.5 / 93.8 / 91.6 for 4k / 8k / 16k.
- LongBench counts match the specification: 200 / 200 / 150 / 200 [S].

## Not proven
- B6 on the old library versions, and the baseline beyond 6 LongBench examples.
- P1 overlap on real model attention (only synthetic tensors were used).
- Any quality, latency or memory claim on a GPU.
