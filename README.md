# TokenCompression

Research code for one question: at the same final KV budget, does passing prompt-compression (Stage 1) scores
into KV-cache eviction (Stage 2) preserve answers better than running the two stages independently?

**Status: one verified 60-question pilot; coupling showed no benefit.** See `docs/PILOT_RESULTS.md`, `docs/CLAIMS.md` and `docs/AUDIT.md`.
The pilot is too small for general claims.

## Method
1. **Stage 1** compresses the context with LLMLingua-2 (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`) or ECA-HC, an extractive sentence selector.
2. **Stage 2** evicts KV entries once, right after prefill, per layer and KV head, using SnapKV scores.
3. **Bayes-KV** couples them: `score = (s_norm + eps)^(1-gamma) * P^gamma`, where `P` is the Stage 1 score of each token. Controls: gamma 0, shuffled prior, entity-only prior.

The KV budget is the number of prompt entries kept. Generated tokens are reported separately.

## Run
GPU: open `archive/Token_Compression_Capstone_Master_Colab_FIXED.ipynb` in Colab and run it in order.

CPU tests (the notebook also runs the main checks):
```
pip install -e ".[test]"
pytest
```
Check the saved results against the dataset and the gates in `configs/gates.yaml`, then apply the pilot rules:
```
python scripts/verify_results.py --rebuild results/pilot/pilot_coupling_97c7fa5.jsonl
python scripts/analyze_pilot.py results/pilot/pilot_coupling_97c7fa5.jsonl
```
Main run (GPU, rules in `docs/MAIN_RUN.md`). First a check on used questions, then the run, which can be stopped and resumed:
```
python scripts/run_benchmark.py --config configs/main_qwen.yaml --smoke 1 --out /content/smoke.jsonl
python scripts/run_benchmark.py --config configs/main_qwen.yaml --all --out /content/main_qwen.jsonl
python scripts/verify_results.py --rebuild /content/main_qwen.jsonl
python scripts/analyze_pilot.py --config configs/main_qwen.yaml /content/main_qwen.jsonl
```
Result rows are only written on a CUDA GPU from a clean commit.

## Layout
`src/tcc` code, `scripts` entry points, `configs` run settings, `tests` checks, `results` verified outputs, `archive` the Colab notebook.
