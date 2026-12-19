"""Token Compression Capstone (tcc) package.

Two-stage inference-time token compression:
- Stage 1: Prompt compression (ECA-HC, LLMLingua-2, truncation/random controls)
- Stage 2: KV-cache eviction (SnapKV, Bayes-KV, StreamingLLM/H2O baselines)

No fabricated metrics, no silent fallbacks, no FDHC/CSCF controller.
"""

__version__ = "2.0.0"
