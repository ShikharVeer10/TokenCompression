# TokenCompression

Research code for one question: at the same final KV budget, does passing prompt-compression (Stage 1) scores
into KV-cache eviction (Stage 2) preserve answers better than running the two stages independently?

**Status: no validated results yet.** The uncompressed baseline is being checked first. See `docs/AUDIT.md` and `docs/CLAIMS.md`.

## Method
1. **Stage 1** compresses the context with LLMLingua-2 (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`) or ECA-HC, an extractive sentence selector.
2. **Stage 2** evicts KV entries once, right after prefill, per layer and KV head, using SnapKV scores.
3. **Bayes-KV** couples them: `score = (s_norm + eps)^(1-gamma) * P^gamma`, where `P` is the Stage 1 score of each token. Controls: gamma 0, shuffled prior, entity-only prior.

The KV budget is the number of prompt entries kept. Generated tokens are reported separately.

## Run
GPU: open `archive/Token_Compression_Capstone_Master_Colab_FIXED.ipynb` in Colab and run it in order.

The full CPU test suite is in git history (`git checkout b0f0027 -- tests`); the notebook runs the main checks.
Result rows are only written on a CUDA GPU from a clean commit.

## Layout
`src/tcc` code, `scripts` entry points, `configs` run settings, `archive` the Colab notebook.
