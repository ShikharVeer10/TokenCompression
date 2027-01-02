"""Run a config and append one row per (dataset, example, condition). Requires a GPU.

Conditions with the same Stage 1 share one prefill. Resumable. A results file holds one config and one commit only. OOMs are
stored as rows and count as failures; any other error stops the run.
"""
import argparse
import datetime
import random
import time

import yaml
from _common import excluded_ids, read_jsonl

import torch
from pathlib import Path

from tcc.data.longbench import fetch_archive, load_longbench
from tcc.eval import write_jsonl_row
from tcc.pipeline import Condition
from tcc.runner import load_model, make_rows, provenance

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
size = ap.add_mutually_exclusive_group(required=True)
size.add_argument("--limit", type=int, help="seeded random examples per dataset")
size.add_argument("--all", action="store_true")
size.add_argument("--smoke", type=int, help="GPU check on the N longest already-used (excluded) examples per dataset")
a = ap.parse_args()

cfg = yaml.safe_load(Path(a.config).read_text("utf-8"))
conds = [Condition(**c) for c in cfg["conditions"]]
if len({c.name for c in conds}) != len(conds):
    raise ValueError("Condition names must be unique")
prov = provenance(cfg["model"], cfg["model_revision"], cfg["precision"], cfg, cfg["seed"])
out = Path(a.out)
done = set()
if out.exists():
    for r in read_jsonl(out):
        if (r["config_hash"], r["git_sha"]) != (prov["config_hash"], prov["git_sha"]):
            raise RuntimeError(f"{out} was written by another config or commit; use a new file")
        done.add((r["dataset"], r["example_id"], r["condition"]))

archive = fetch_archive()
skip = excluded_ids(cfg)
work = []  # (example, references, conditions sharing one prompt)
for ds in cfg["datasets"]:
    items, refs = load_longbench(ds, archive)
    if a.smoke:
        items = sorted((it for it in items if (ds, it.example_id) in skip), key=lambda it: -len(it.context))[:a.smoke]
        if not items:
            raise ValueError("--smoke needs a config with an exclude file")
    else:
        items = [it for it in items if (ds, it.example_id) not in skip]
    if a.limit:
        items = random.Random(cfg["seed"]).sample(items, a.limit)
    for it in items:
        groups = {}
        for c in conds:
            if (ds, it.example_id, c.name) not in done:
                groups.setdefault(c.stage1_key, []).append(c)
        work += [(it, refs[it.example_id], g) for g in groups.values()]
total = sum(len(g) for *_, g in work)
print(f"{len(done)} rows done, {total} to run")
if work:
    model, tok = load_model(cfg["model"], cfg["model_revision"], cfg["precision"])
    tools = {}
    if any(c.stage1 == "llmlingua2" for c in conds):
        from tcc.stage1.llmlingua2 import LLMLingua2
        tools["llmlingua"] = LLMLingua2(cfg["llmlingua_device"])
    if any(c.stage1 == "longllmlingua" for c in conds):
        from tcc.stage1.llmlingua2 import LongLLMLingua
        tools["longllmlingua"] = LongLLMLingua(cfg["llmlingua_device"])

    def run(it, refs, group, new=None):
        """Rows for one group. If the group runs out of memory, each condition is tried alone before it counts as failed."""
        try:
            return [{"status": "ok", **row} for row in make_rows(group, it, refs, model, tok, max_new_tokens=new, **tools)]
        except torch.cuda.OutOfMemoryError as e:
            error = str(e)
        torch.cuda.empty_cache()
        if len(group) > 1:
            return [row for c in group for row in run(it, refs, [c], new)]
        return [{"status": "oom", "error": error, "dataset": it.dataset, "example_id": it.example_id,
                 "condition": group[0].name, "context_sha256": it.context_sha256,
                 "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}]

    first = {}
    for job in work:
        first.setdefault(job[2][0].stage1_key, job)
    for job in list(first.values()) * cfg["warmup_runs"]:  # every group, discarded
        run(*job, 8)
    start, n = time.time(), 0
    for it, refs, group in work:
        for row in run(it, refs, group):
            write_jsonl_row(out, {**prov, "warmup_runs_per_condition": cfg["warmup_runs"], **row})
            n += 1
            print(f"{n}/{total} {it.dataset} {row['condition']} {row['status']} {row.get('metrics')} {row.get('prediction', '')[:60]!r}"
                  f" | {(time.time() - start) / n * (total - n) / 60:.0f} min left")
