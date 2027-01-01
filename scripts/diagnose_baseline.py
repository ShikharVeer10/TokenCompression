"""Phase 2, defect B6: why did the uncompressed baseline fail? Requires a GPU.

One precision per process. Each prompt runs through our loop and through
model.generate(); full text, stop reason and first logits are saved.
"""
import argparse
import json

from _common import ROOT

import torch

from tcc.data.longbench import MAX_NEW_TOKENS, fetch_archive, load_longbench
from tcc.eval import qa_f1_score, score, write_jsonl_row
from tcc.generate import generate
from tcc.pipeline import eos_ids
from tcc.prompting import build_prompt
from tcc.runner import load_model, provenance

OLD_SYSTEM = ("You are a technical diagnostic assistant. Answer the question directly and concisely in 1 sentence. "
              "Explicitly include all exact error codes, identifiers, IP addresses, UUIDs, and root causes mentioned in the context. "
              "Do not include conversational greetings or filler.")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
ap.add_argument("--precision", required=True)
ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
ap.add_argument("--longbench", type=int, default=2, help="examples per QA task")
a = ap.parse_args()

prov = provenance(a.model, a.revision, a.precision, vars(a), 0)
model, tok = load_model(a.model, a.revision, a.precision, a.attn)
eos = eos_ids(model)
jobs = []
for it in json.loads((ROOT / "demo/incidents.json").read_text("utf-8"))["items"]:
    text = (f"<|im_start|>system\n{OLD_SYSTEM}<|im_end|>\n<|im_start|>user\nContext:\n{it['context']}\n\n"
            f"Question: {it['query']}<|im_end|>\n<|im_start|>assistant\n")
    jobs.append(("demo", it["name"], tok(text)["input_ids"], 96, lambda p, r=it["ground_truth"]: qa_f1_score(p, r)))
if a.longbench:
    archive = fetch_archive()
    for ds in ("qasper", "hotpotqa", "multifieldqa_en"):
        items, refs = load_longbench(ds, archive)
        for it in items[: a.longbench]:
            ids = build_prompt(tok, ds, it.context, it.question).input_ids
            jobs.append((ds, it.example_id, ids, MAX_NEW_TOKENS[ds], lambda p, r=refs[it.example_id]: score("qa_f1", p, r)))

out = ROOT / "results/diagnostics/b6.jsonl"
for ds, name, ids, new, f1 in jobs:
    x = torch.tensor([ids], device=model.device)
    row = {**prov, "attn": a.attn, "dataset": ds, "example_id": name, "prompt_tokens": len(ids), "eos_ids": eos}
    try:
        g = generate(model, x, new, eos)
        ref = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=new, do_sample=False,
                             temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)[0, x.shape[1]:].tolist()
        text = tok.decode(g.token_ids, skip_special_tokens=True)
        row |= {"status": "ok", "prediction": text, "stop_reason": g.stop_reason, "generated_tokens": len(g.token_ids),
                "first_top5": [(tok.decode([i]), v) for i, v in g.first_top5], "qa_f1": f1(text),
                "loop_equals_hf_generate": g.token_ids == ref}
    except (FloatingPointError, torch.cuda.OutOfMemoryError) as e:
        row |= {"status": type(e).__name__, "error": str(e)}
        torch.cuda.empty_cache()
    import datetime
    write_jsonl_row(out, row | {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print(f"\n[{a.precision}/{a.attn}] {ds} {name[:30]} {row['status']}", {k: row.get(k) for k in ("stop_reason", "generated_tokens", "loop_equals_hf_generate", "qa_f1")})
    print(row.get("prediction", row.get("error")))
