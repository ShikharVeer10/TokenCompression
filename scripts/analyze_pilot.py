"""Apply the rules in docs/PILOT.md, or with --config those in docs/MAIN_RUN.md. Run verify_results.py first."""
import argparse
import hashlib
import json

import numpy as np
import yaml
from _common import ROOT, excluded_ids, read_jsonl

DATASETS = ("qasper", "hotpotqa", "multifieldqa_en")
CONDITIONS = ("full", "llmlingua2", "snapkv", "decoupled", "coupled", "shuffled", "ecahc", "ecahc_snapkv")
PAIRS = (("coupled", "decoupled"), ("coupled", "shuffled"), ("ecahc_snapkv", "decoupled"), ("ecahc", "llmlingua2"))


def load(rows, per_dataset=20, conditions=CONDITIONS):
    """{dataset: {condition: scores}} on examples where every condition finished. Raises on a partial run.

    per_dataset: a count, or {dataset: count}.
    """
    if isinstance(per_dataset, int):
        per_dataset = dict.fromkeys(DATASETS, per_dataset)
    if len({(r["config_hash"], r["git_sha"]) for r in rows}) != 1:
        raise ValueError("Rows come from more than one config or commit")
    table = {}
    for r in rows:
        cell = table.setdefault(r["dataset"], {}).setdefault(r["example_id"], {})
        if r["condition"] in cell:
            raise ValueError("Duplicate row")
        cell[r["condition"]] = r["metrics"]["qa_f1"] if r["status"] == "ok" else None
    if set(table) != set(per_dataset) or any(
            len(ex) != per_dataset[ds] or any(set(c) != set(conditions) for c in ex.values()) for ds, ex in table.items()):
        raise ValueError("The run is not complete; finish the run before looking at the decision")
    out, dropped = {}, 0
    for ds in per_dataset:
        ex = table[ds]
        ok = [c for c in ex.values() if None not in c.values()]
        dropped += len(ex) - len(ok)
        if not ok:
            raise ValueError(f"{ds}: every example ran out of memory")
        out[ds] = {c: np.array([e[c] for e in ok]) for c in conditions}
    return out, dropped


def compare(data, a, b, resamples=10000, seed=0):
    rng, mean, boots = np.random.default_rng(seed), [], []
    for ds in data:
        d = data[ds][a] - data[ds][b]
        mean.append(d.mean())
        boots.append(d[rng.integers(0, len(d), (resamples, len(d)))].mean(1))
    low, high = np.percentile(np.mean(boots, 0), [2.5, 97.5])
    return float(np.mean(mean)), float(low), float(high)


def sign_flip_p(data, a, b, resamples=10000, seed=0):
    """Two-sided paired sign-flip test of the equal-weight mean difference."""
    rng, obs, null = np.random.default_rng(seed), 0.0, np.zeros(resamples)
    for ds in data:
        d = data[ds][a] - data[ds][b]
        obs += d.mean()
        null += (rng.choice([-1.0, 1.0], (resamples, len(d))) * d).mean(1)
    return float((1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (1 + resamples))


def holm(ps):
    """Holm-adjusted p-values, in input order."""
    out, top = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        top = max(top, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = top
    return out


def analyze_config(rows, cfg, counts):
    """Main run: primary comparisons with Holm, secondary ones as intervals only."""
    if {r["config_hash"] for r in rows} != {hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()}:
        raise ValueError("The results were not produced by this config")
    used = excluded_ids(cfg)
    if any((r["dataset"], r["example_id"]) in used for r in rows):
        raise ValueError("The results contain examples that must be excluded")
    names = [c["name"] for c in cfg["conditions"]]
    left = {ds: counts[ds] - sum(d == ds for d, _ in used) for ds in cfg["datasets"]}
    data, dropped = load(rows, left, names)
    print(f"Examples: {left}; left out (out of memory): {dropped}\n\nMean QA F1")
    for c in names:
        f1 = [data[ds][c].mean() for ds in cfg["datasets"]]
        print(f"  {c:18}", *(f"{ds}={x:.3f}" for ds, x in zip(cfg["datasets"], f1)), f"mean={np.mean(f1):.3f}")
    adj = holm([sign_flip_p(data, a, b) for a, b in cfg["primary"]])
    print("\nPrimary: difference [95% interval], Holm-adjusted p")
    for (a, b), p in zip(cfg["primary"], adj):
        m, lo, hi = compare(data, a, b)
        verdict = "inconclusive" if p >= 0.05 else "better" if m > 0 else "worse"
        print(f"  {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f} -> {verdict}")
    print("\nSecondary (no claims)")
    for a, b in cfg["secondary"]:
        print("  {} - {}: {:+.3f} [{:+.3f}, {:+.3f}]".format(a, b, *compare(data, a, b)))


def decide(vs_decoupled, vs_shuffled):
    if vs_decoupled[1] > 0 and vs_shuffled[1] > 0:
        return "GO"
    return "STOP" if vs_decoupled[2] < 0.02 else "INCONCLUSIVE"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--config", help="main-run config; omit for the pilot")
    args = ap.parse_args()
    if args.config:
        from tcc.data.longbench import EXPECTED_COUNTS

        analyze_config(read_jsonl(args.file), yaml.safe_load((ROOT / args.config).read_text("utf-8")), EXPECTED_COUNTS)
        raise SystemExit
    data, dropped = load(read_jsonl(args.file))
    print(f"Examples left out (out of memory): {dropped}\n\nMean QA F1")
    for c in CONDITIONS:
        print(f"  {c:13}", *(f"{ds}={data[ds][c].mean():.3f}" for ds in DATASETS))
    res = {p: compare(data, *p) for p in PAIRS}
    print("\nDifference [95% interval]")
    for (a, b), (m, lo, hi) in res.items():
        print(f"  {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("\nDecision for coupling:", decide(res[PAIRS[0]], res[PAIRS[1]]))
