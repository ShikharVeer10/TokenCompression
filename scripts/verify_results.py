"""Recompute every metric and check every row against the original dataset. Exits 1 on any mismatch.

Also reports the acceptance gates in configs/gates.yaml. A failed gate is printed, never hidden or relaxed.
--rebuild needs the tokenizer: it decodes the saved tokens and rebuilds every prompt that does not need a compression model.
"""
import argparse
import sys
from collections import Counter, defaultdict

import yaml
from _common import ROOT, read_jsonl

from tcc.data.dedupe import check_context_duplicates
from tcc.data.longbench import METRIC, fetch_archive, load_longbench
from tcc.eval import score, validate_row_provenance
from tcc.pipeline import Condition, run_stage1
from tcc.prompting import build_prompt
from tcc.runner import sha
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


def rebuild(r, item, tok):
    """Problems found when the saved answer and prompt are rebuilt from tokens and the raw dataset."""
    if r["status"] == "oom":
        return []
    bad = [] if tok.decode(r["token_ids"], skip_special_tokens=True) == r["prediction"] else ["decoded answer"]
    cond = Condition(**r["condition_spec"])
    if cond.stage1 not in ("llmlingua2", "longllmlingua"):
        text = run_stage1(cond, item, tok).text
        p = build_prompt(tok, item.dataset, text, item.question)
        if (sha(text), sha(p.text), len(p.input_ids)) != (r["stage1_sha256"], r["prompt_sha256"], r["prompt_tokens"]):
            bad.append("rebuilt prompt")
    return bad


def gates(rows, contexts, spec):
    """[(gate, status, detail)]. contexts: one text per distinct example."""
    ok = [r for r in rows if r["status"] == "ok"]
    out = []

    def add(name, failed, total):
        out.append((name, "N/A" if not total else "FAIL" if failed else "PASS", f"{failed} of {total} fail"))

    tol = spec["budget_compliance"]["max_abs_error"]
    s1 = [r for r in ok if r["condition_spec"]["retention"] is not None]
    add("budget_compliance", sum(abs(r["context_tokens_after"] / r["context_tokens_before"] - r["condition_spec"]["retention"]) > tol for r in s1), len(s1))
    limit = spec["deduplication"]["max_within_context_repeat_rate"]
    add("deduplication", sum(check_context_duplicates(c, limit)["repeat_rate"] > limit for c in contexts), len(contexts))
    s2 = [r for r in ok if r["condition_spec"]["kv_budget"] is not None]
    add("eviction_triggered", sum(r["evicted_prompt_tokens"] < spec["eviction_triggered"]["min_evicted_tokens"] for r in s2), len(s2))
    add("provenance", sum(r["code_path"] != spec["provenance"]["required_code_path"] for r in rows), len(rows))
    add("warmup_discarded", sum(r.get("warmup_runs_per_condition", 0) < spec["warmup_discarded"]["min_warmup_runs"] for r in rows), len(rows))
    out.append(("relative_task_score_at_50pct", "N/A" if not any(r["condition_spec"]["retention"] == 0.5 for r in ok) else "NOT CHECKED", "needs a 50% prompt budget"))
    out += [(g, "SEE TESTS", "tests/test_stage2.py and tests/test_generate.py") for g in ("snapkv_reference_overlap", "bayes_kv_gamma_zero_identity")]
    assert {g for g, *_ in out} == set(spec), "a gate has no check"
    return out


def main(paths, archive=None, tok=None):
    archive = archive or fetch_archive()
    data, seen, errors, summary = {}, Counter(), [], defaultdict(list)
    for path in paths:
        rows = read_jsonl(path)
        if not rows:
            errors.append(f"{path}: no rows")
        if len({(r.get("config_hash"), r.get("git_sha")) for r in rows}) > 1:
            errors.append(f"{path}: rows from more than one config or commit")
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
            if tok:
                bad += rebuild(r, data[ds][0][r["example_id"]], tok)
            if seen[key] > 1:
                bad.append("duplicate row")
            errors += [f"{path}:{i}: {b}" for b in bad]
            summary[ds, r["condition"]].append(r)
    for (ds, c), rs in sorted(summary.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        mean = 100 * sum(r["metrics"][METRIC[ds]] for r in ok) / len(ok) if ok else float("nan")
        evicted = sum(r["evicted_prompt_tokens"] > 0 for r in ok)
        print(f"{ds:16} {c:24} n={len(rs)} oom={len(rs) - len(ok)} {METRIC[ds]}={mean:.2f} evicted={evicted}/{len(ok)}")
    rows = [r for rs in summary.values() for r in rs]
    texts = [data[ds][0][i].context for ds, i in sorted({(r["dataset"], r["example_id"]) for r in rows})]
    print("\nAcceptance gates")
    for name, status, detail in gates(rows, texts, yaml.safe_load((ROOT / "configs/gates.yaml").read_text("utf-8"))["gates"]):
        print(f"  {name:30} {status:10} {detail}")
    print("\n".join(errors) if errors else "All rows verified")
    return 1 if errors else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--archive")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    tok = None
    if a.rebuild:
        from transformers import AutoTokenizer

        models = {(r["model_id"], r["model_revision"]) for f in a.files for r in read_jsonl(f)}
        if len(models) != 1:
            sys.exit("--rebuild needs results from exactly one model")
        name, rev = models.pop()
        tok = AutoTokenizer.from_pretrained(name, revision=rev)
    sys.exit(main(a.files, a.archive, tok))
