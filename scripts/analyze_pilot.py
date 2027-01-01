"""Apply the rules in docs/PILOT.md to a pilot results file. Run verify_results.py on the file first."""
import argparse

import numpy as np
from _common import read_jsonl

DATASETS = ("qasper", "hotpotqa", "multifieldqa_en")
CONDITIONS = ("full", "llmlingua2", "snapkv", "decoupled", "coupled", "shuffled", "ecahc", "ecahc_snapkv")
PAIRS = (("coupled", "decoupled"), ("coupled", "shuffled"), ("ecahc_snapkv", "decoupled"), ("ecahc", "llmlingua2"))


def load(rows, per_dataset=20):
    """{dataset: {condition: scores}} on examples where every condition finished. Raises on a partial pilot."""
    if len({(r["config_hash"], r["git_sha"]) for r in rows}) != 1:
        raise ValueError("Rows come from more than one config or commit")
    table = {}
    for r in rows:
        cell = table.setdefault(r["dataset"], {}).setdefault(r["example_id"], {})
        if r["condition"] in cell:
            raise ValueError("Duplicate row")
        cell[r["condition"]] = r["metrics"]["qa_f1"] if r["status"] == "ok" else None
    if set(table) != set(DATASETS) or any(
            len(ex) != per_dataset or any(set(c) != set(CONDITIONS) for c in ex.values()) for ex in table.values()):
        raise ValueError("The pilot is not complete; finish the run before looking at the decision")
    out, dropped = {}, 0
    for ds, ex in table.items():
        ok = [c for c in ex.values() if None not in c.values()]
        dropped += len(ex) - len(ok)
        if not ok:
            raise ValueError(f"{ds}: every example ran out of memory")
        out[ds] = {c: np.array([e[c] for e in ok]) for c in CONDITIONS}
    return out, dropped


def compare(data, a, b, resamples=10000, seed=0):
    rng, mean, boots = np.random.default_rng(seed), [], []
    for ds in DATASETS:
        d = data[ds][a] - data[ds][b]
        mean.append(d.mean())
        boots.append(d[rng.integers(0, len(d), (resamples, len(d)))].mean(1))
    low, high = np.percentile(np.mean(boots, 0), [2.5, 97.5])
    return float(np.mean(mean)), float(low), float(high)


def decide(vs_decoupled, vs_shuffled):
    if vs_decoupled[1] > 0 and vs_shuffled[1] > 0:
        return "GO"
    return "STOP" if vs_decoupled[2] < 0.02 else "INCONCLUSIVE"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    data, dropped = load(read_jsonl(ap.parse_args().file))
    print(f"Examples left out (out of memory): {dropped}\n\nMean QA F1")
    for c in CONDITIONS:
        print(f"  {c:13}", *(f"{ds}={data[ds][c].mean():.3f}" for ds in DATASETS))
    res = {p: compare(data, *p) for p in PAIRS}
    print("\nDifference [95% interval]")
    for (a, b), (m, lo, hi) in res.items():
        print(f"  {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("\nDecision for coupling:", decide(res[PAIRS[0]], res[PAIRS[1]]))
