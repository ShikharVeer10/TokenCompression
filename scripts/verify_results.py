"""Recompute every metric and check every row against the original dataset. Exits 1 on any mismatch."""
import argparse
import sys
from collections import Counter, defaultdict

from _common import read_jsonl

from tcc.data.longbench import METRIC, fetch_archive, load_longbench
from tcc.eval import score, validate_row_provenance
from tcc.stage2.kv_memory import analytic_kv_bytes


def check(r, item, refs):
    bad = []
    try:
        validate_row_provenance(r)
    except ValueError as e:
        bad.append(str(e))
    if r["context_sha256"] != item.context_sha256:
        bad.append("context hash")
    if r["status"] == "oom":
        return bad
    m = METRIC[r["dataset"]]
    if r["references"] != refs:
        bad.append("references")
    if set(r["metrics"]) != {m} or abs(r["metrics"][m] - score(m, r["prediction"], refs)) > 1e-12:
        bad.append("metric")
    budget, kept, n = r["condition_spec"]["kv_budget"], r["kept_prompt_tokens"], r["prompt_tokens"]
    if kept != (n if budget is None else min(n, budget)) or r["evicted_prompt_tokens"] != n - kept:
        bad.append("KV budget")
    s = r["kv_shape"]
    if r["prompt_kv_bytes"] != analytic_kv_bytes(s["layers"], 1, s["kv_heads"], kept, s["head_dim"], s["element_size"]):
        bad.append("KV bytes")
    if r["final_cache_tokens"] != kept + r["generated_tokens"] - 1 or r["generated_tokens"] != len(r["token_ids"]):
        bad.append("token counts")
    return bad


def main(paths, archive=None):
    archive = archive or fetch_archive()
    data, seen, errors, summary = {}, Counter(), [], defaultdict(list)
    for path in paths:
        rows = read_jsonl(path)
        if not rows:
            errors.append(f"{path}: no rows")
        for i, r in enumerate(rows, 1):
            ds = r["dataset"]
            if ds not in data:
                items, refs = load_longbench(ds, archive)
                data[ds] = ({x.example_id: x for x in items}, refs)
            if r["example_id"] not in data[ds][0]:
                errors.append(f"{path}:{i}: unknown example")
                continue
            key = (path, ds, r["example_id"], r["condition"])
            seen[key] += 1
            bad = check(r, data[ds][0][r["example_id"]], data[ds][1][r["example_id"]])
            if seen[key] > 1:
                bad.append("duplicate row")
            errors += [f"{path}:{i}: {b}" for b in bad]
            summary[ds, r["condition"]].append(r)
    for (ds, c), rs in sorted(summary.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        mean = 100 * sum(r["metrics"][METRIC[ds]] for r in ok) / len(ok) if ok else float("nan")
        evicted = sum(r["evicted_prompt_tokens"] > 0 for r in ok)
        print(f"{ds:16} {c:24} n={len(rs)} oom={len(rs) - len(ok)} {METRIC[ds]}={mean:.2f} evicted={evicted}/{len(ok)}")
    print("\n".join(errors) if errors else "All rows verified")
    return 1 if errors else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--archive")
    a = ap.parse_args()
    sys.exit(main(a.files, a.archive))
