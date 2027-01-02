"""Run a config and append one row per (dataset, example, condition). Requires a GPU.

Resumable. A results file holds one config and one commit only. OOMs are
stored as rows and count as failures; any other error stops the run.
"""
import argparse
import datetime
import random
import time

import yaml
from _common import read_jsonl

import torch
from pathlib import Path

from tcc.data.longbench import fetch_archive, load_longbench
from tcc.eval import write_jsonl_row
from tcc.pipeline import Condition
from tcc.runner import load_model, make_row, provenance

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
size = ap.add_mutually_exclusive_group(required=True)
size.add_argument("--limit", type=int, help="seeded random examples per dataset")
size.add_argument("--all", action="store_true")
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
work = []
for ds in cfg["datasets"]:
    items, refs = load_longbench(ds, archive)
    if a.limit:
        items = random.Random(cfg["seed"]).sample(items, a.limit)
    work += [(it, refs[it.example_id], c) for it in items for c in conds if (ds, it.example_id, c.name) not in done]
print(f"{len(done)} rows done, {len(work)} to run")
if work:
    model, tok = load_model(cfg["model"], cfg["model_revision"], cfg["precision"])
    lingua = None
    if any(c.stage1 == "llmlingua2" for c in conds):
        from tcc.stage1.llmlingua2 import LLMLingua2
        lingua = LLMLingua2(cfg["llmlingua_device"])
    first = {}
    for job in work:
        first.setdefault(job[2].name, job)
    for it, refs, c in list(first.values()) * cfg["warmup_runs"]:  # every condition, discarded
        try:
            make_row(c, it, refs, model, tok, lingua, 8)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()  # the timed run records it
    start = time.time()
    for n, (it, refs, c) in enumerate(work, 1):
        try:
            row = {"status": "ok", **make_row(c, it, refs, model, tok, lingua)}
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            row = {"status": "oom", "error": str(e), "dataset": it.dataset, "example_id": it.example_id, "condition": c.name,
                   "context_sha256": it.context_sha256, "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write_jsonl_row(out, {**prov, "warmup_runs_per_condition": cfg["warmup_runs"], **row})
        print(f"{n}/{len(work)} {it.dataset} {c.name} {row['status']} {row.get('metrics')} {row.get('prediction', '')[:80]!r} | {(time.time() - start) / n * (len(work) - n) / 60:.0f} min left")
