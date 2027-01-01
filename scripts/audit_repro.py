"""Reproduce the CPU-checkable defects listed in docs/AUDIT.md (Phase 0).

usage: python scripts/audit_repro.py NOTEBOOK.ipynb LONGBENCH_data.zip OFFICIAL_snapkv_utils.py OFFICIAL_longbench_metrics.py
Prints evidence only. Produces no benchmark result.
"""
import ast
import importlib.util
import json
import re
import statistics as st
import string
import sys
import types
import zipfile
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tcc.eval.metrics import qa_f1_score, rouge_l_f1
from tcc.stage1.ecahc import ECAHCConfig, ecahc_compress
from tcc.stage2.snapkv import compute_snapkv_scores

nb_path, zip_path, snap_path, metrics_path = sys.argv[1:5]
cells = ["".join(c["source"]) for c in json.load(open(nb_path, encoding="utf-8"))["cells"]]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nodes(cell, names):
    """Execute only the named top-level defs/assignments of a notebook cell."""
    keep = []
    for n in ast.parse(cells[cell]).body:
        nm = getattr(n, "name", None) or (getattr(n.targets[0], "id", None) if isinstance(n, ast.Assign) else None)
        if nm in names:
            keep.append(n)
    assert len(keep) == len(names), (cell, names)
    return compile(ast.Module(keep, []), f"cell{cell}", "exec")


print("== M6 syntax")
for i, s in enumerate(cells):
    if s.startswith(("import", "#", "\n")) and not s.startswith("# CAP"):
        try:
            ast.parse(s)
        except SyntaxError as e:
            if i == 37:
                print(f"cell {i}: {e}")

ns = {"re": re, "List": list, "Set": set}
exec(nodes(8, ["ENTITY_PATTERNS", "ENTITY_REGEX", "extract_critical_entities"]), ns)
ns["List"], ns["Set"] = __import__("typing").List, __import__("typing").Set
ents = ns["extract_critical_entities"]
print("== M12 regex on ordinary words:", ents("The network income was included in the internet audit; status failed; a well-known code review."))

m = {"re": re, "string": string, "Counter": Counter}
exec(nodes(15, ["normalize_text", "compute_academic_metrics", "BENCHMARK_SCENARIOS"]), m)
print("== M8 gold answer scored against itself")
for s in m["BENCHMARK_SCENARIOS"]:
    r = m["compute_academic_metrics"](s["ground_truth"], s["ground_truth"], s["key_entities"])
    c = s["context"]
    print(f"{s['name']}: F1={r['f1']} entity_recall={r['entity_recall']}; M1 context is 4x repeat: {c == c[:len(c)//4]*4}")

print("== LongBench archive (M2, M4, B2)")
zf = zipfile.ZipFile(zip_path)
for name, want in dict(qasper=200, hotpotqa=200, multifieldqa_en=150, gov_report=200, qmsum=200).items():
    member = next(n for n in zf.namelist() if n.endswith(f"/{name}.jsonl"))
    rows = [json.loads(l) for l in zf.read(member).decode("utf-8").splitlines() if l.strip()]
    leak = novel = 0
    for r in rows:
        e = ents(r["input"] + " " + " ".join(r["answers"][:1]))
        new = [x for x in e if x.lower() not in r["input"].lower()]
        novel += bool(new)
    print(f"{name}: n={len(rows)} (want {want}) empty_input={sum(not r['input'].strip() for r in rows)} "
          f"multi_ref={sum(len(r['answers']) > 1 for r in rows)} "
          f"rows whose entity_tokens contain answer-only strings={novel}")
    if name == "qmsum":
        print("  first 3 context chars:", [len(r["context"]) for r in rows[:3]], "-> cell 26 keeps 3000")

print("== P1 package SnapKV vs official (ungrouped heads, sink=0 so candidate sets match)")
off = load("official_snapkv", snap_path)
for scale in (1.0, 3.0):
    ov, ov_rank = [], []
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        q = torch.randn(1, 4, 1024, 64, generator=g) * scale ** 0.5
        k = torch.randn(1, 4, 1024, 64, generator=g) * scale ** 0.5
        # some queries attend mostly to the window: realistic recency mass
        k[:, :, -32:] += 0.5 * q[:, :, -32:]
        cap, w = 256, 32
        pos = torch.arange(1024.0).view(1, 1, -1, 1).expand(1, 4, -1, 64)
        kept, _ = off.SnapKVCluster(window_size=w, max_capacity_prompt=cap).update_kv(k, q, pos, None, 1)
        _, vals = off.SnapKVCluster(window_size=w, max_capacity_prompt=cap).update_kv(k, q, pos, None, 1)
        o = vals[0, :, : cap - w, 0].long()
        p = compute_snapkv_scores(q[:, :, -w:], k, sink_size=0).topk(cap - w, -1).indices[0]
        ov += [len(set(a.tolist()) & set(b.tolist())) / (cap - w) for a, b in zip(o, p)]
    print(f"logit scale {scale}: mean overlap={st.mean(ov):.3f} min={min(ov):.3f} (gate needs >= 0.99)")

print("== P2 ECA-HC")
ws = lambda t: len(t.split())
long_first = "error code " + "alpha " * 200 + ". Short one. Short two."
_, meta = ecahc_compress(long_first, "error code", ws, ECAHCConfig(target_ratio=0.1))
print("over-long first pick:", meta["compressed_tokens"], "tokens vs budget", meta["target_budget"])
para = " ".join(f"Fact {i} is that node {i} has value {i*7}." for i in range(5))
out, meta = ecahc_compress(" ".join([para] * 4), "node 3 value", ws, ECAHCConfig(target_ratio=0.5))
sents = re.findall(r"Fact \d+", out)
print("repeated text: kept", len(sents), "sentences,", len(set(sents)), "unique")

print("== scorer vs official LongBench metrics")
try:
    for missing in ("jieba", "fuzzywuzzy"):
        if importlib.util.find_spec(missing) is None:
            sys.modules[missing] = types.SimpleNamespace(fuzz=None)
    lb = load("lb_metrics", metrics_path)
    pairs = [("The cat, sat.", "a cat sat"), ("", ""), ("x", "y"), ("Paris, France", "paris"), ("State-of-the-art result", "state of the art result")]
    for a, b in pairs:
        print(repr(a), repr(b), "qa_f1 ours/official", round(qa_f1_score(a, b), 4), round(lb.qa_f1_score(a, b), 4),
              "| rougeL", round(rouge_l_f1(a, b), 4), round(lb.rouge_score(a, b), 4))
except ImportError as e:
    print("official scorer not importable here:", e)
