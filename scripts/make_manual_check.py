"""Write docs/MANUAL_CHECK.md: 30 seeded random rows for a human to read."""
import argparse
import random

from _common import ROOT, read_jsonl

from tcc.data.longbench import fetch_archive, load_longbench

ap = argparse.ArgumentParser()
ap.add_argument("file")
a = ap.parse_args()
rows = [r for r in read_jsonl(a.file) if r["status"] == "ok"]
if len(rows) < 30:
    raise SystemExit(f"Need at least 30 ok rows, found {len(rows)}")
archive, q = fetch_archive(), {}
for ds in {r["dataset"] for r in rows}:
    q.update({x.example_id: x.question for x in load_longbench(ds, archive)[0]})
out = [f"# Manual check\n\nGenerated from `{a.file}` (commit {rows[0]['git_sha'][:10]}), 30 random rows, seed 0.\n"]
for i, r in enumerate(random.Random(0).sample(rows, 30), 1):
    out.append(f"## {i}. {r['dataset']} `{r['example_id']}` ({r['condition']})\n\n- Question: {q[r['example_id']] or '(summarise)'}\n"
               f"- References: {r['references']}\n- Prediction: {r['prediction']!r}\n- Score: {r['metrics']}; stop: {r['stop_reason']}\n- Reads correct? [ ]\n")
(ROOT / "docs/MANUAL_CHECK.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
print("wrote docs/MANUAL_CHECK.md")
