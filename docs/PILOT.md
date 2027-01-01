# Pilot rules (written before any pilot result)

**Question:** at the same KV budget, does passing Stage 1 scores to Stage 2 improve answers?

**Setup:** `configs/pilot_coupling.yaml`. 20 random examples (seed 13) from each of QASPER, HotpotQA and MultiFieldQA-en.
Retention 0.6, KV budget 512, gamma 0.2. None of these may be changed after seeing results.

**Measure:** difference in official QA F1 on the same examples, averaged with equal weight per dataset, with a 95%
bootstrap interval (10,000 resamples within each dataset).

| Result | Decision |
|---|---|
| Coupled - decoupled and coupled - shuffled both have intervals above 0 | GO: plan the full experiments |
| Coupled - decoupled interval lies entirely below +0.02 | STOP: drop coupling as the main claim |
| Anything else | INCONCLUSIVE: no claim; decide whether a larger run is worth the cost |

**Secondary, no decision attached:** `ecahc_snapkv` - `decoupled`, and `ecahc` - `llmlingua2`.

**Limits**
- 60 examples can only detect a fairly large effect.
- The pilot uses LongBench test examples, so the final experiments must exclude these 60.
- An example where any condition runs out of memory is left out of every comparison, and the number is reported.
- If the `full` answers do not read sensibly, stop: the other comparisons mean nothing.
