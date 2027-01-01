"""Phase 2, defect B6: why did the uncompressed baseline fail? Requires a GPU.

One precision per process. Each prompt runs through our loop and through
model.generate(); full text, stop reason and first logits are saved.
"""
import argparse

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

# The archived notebook's handwritten prompts (one paragraph x4). Diagnosis only, never a result.
INCIDENTS = [
    {
        'name': 'Cloud Incident Post-Mortem',
        'context': "At 2026-10-24T03:14:07Z, Kubernetes worker node k8s-worker-prod-04 (IP: 10.0.4.12) experienced memory saturation. Pod pod-ingress-gateway-77f98d4b8-x2k9l running nginx-ingress controller crashed with exit code 137 (OOMKilled). The node cgroup memory limit was configured at 32768MB, but resident memory consumption peaked at 34120MB. Kernel dmesg reported: 'Out of memory: Kill process 89142 (envoy) score 941 or sacrifice child'. Simultaneously, Envoy gateway dropped 4820 requests with status code HTTP_503 over a duration of 45 seconds. Database connection pool on postgres-cluster-east saturated at 1000/1000 active sessions with latency 4820ms. The root cause was identified as memory leak in custom Lua authentication plugin auth-v2.1.4. Remediation requires restarting ingress controller with memory limit raised to 49152MB and rolling back plugin to auth-v2.1.2. Incident logged by Site Reliability Engineering with ticket identifier INC-849104-CRIT." * 4,
        'query': 'Which worker node and pod crashed with OOMKilled, what was the crash exit code, and what was the root cause?',
        'ground_truth': 'Worker node k8s-worker-prod-04 and pod pod-ingress-gateway-77f98d4b8-x2k9l crashed with exit code 137 due to a memory leak in custom Lua authentication plugin auth-v2.1.4.',
    },
    {
        'name': 'Financial DB Deadlock Audit',
        'context': 'During batch reconciliation at 2026-10-24 14:02:11 UTC, PostgreSQL primary instance db-core-rw-01 encountered transaction deadlocks. Transaction TXN_88194A (PID 14201) held RowExclusiveLock on table settlement_ledger and attempted to acquire ExclusiveLock on account_balances. Concurrently, transaction TXN_88194B (PID 14255) held RowExclusiveLock on account_balances and requested RowExclusiveLock on settlement_ledger. PostgreSQL deadlock detector aborted TXN_88194B with SQLState error code 40P01: deadlock_detected. The aborted transaction attempted to process payment batch payload with hash 0x9b7a14e823c901f4 for total value $4,850,200. Audit trail recorded rollback timestamp 2026-10-24T14:02:12.894Z on replica host 10.200.14.88. Remediation policy mandates deterministic lock acquisition ordering across all stored procedures and re-queuing batch 0x9b7a14e823c901f4. Audit reference ID: AUDIT-SEC-40P01-9921.' * 4,
        'query': 'What SQLState error code was triggered, which transaction was aborted, and what was the payment payload hash?',
        'ground_truth': 'SQLState error code 40P01 (deadlock_detected) aborted transaction TXN_88194B with payment batch payload hash 0x9b7a14e823c901f4.',
    },
    {
        'name': 'Distributed Consensus Policy',
        'context': 'Distributed consensus cluster raft-prod-global operating with 5 voter nodes failed to achieve quorum at 2026-10-24T08:30:00Z. Node raft-node-03 (UUID: 9a7c41b8-3f1e-4b2a-8c9d-123456789abc) partition severed connectivity to peers raft-node-01 and raft-node-02. Current Raft term incremented from term 408 to term 409 following election timeout of 1500ms on port 2379. Active quorum configuration requires a minimum of 3 healthy voter responses to commit state machine entries. Heartbeat interval is tuned to 150ms with election timeout window [1500ms, 3000ms]. Cluster entered read-only degraded mode with metric etcd_server_has_leader equal to 0 for 18.4 seconds. Network engineers restored BGP route advertisement on subnet 10.100.8.0/24 at 2026-10-24T08:30:19Z, restoring quorum. Incident reference code: NET-RAFT-TERM409-FAIL.' * 4,
        'query': 'Which node UUID caused partition, what was the election timeout and port, and what term was incremented?',
        'ground_truth': 'Node UUID 9a7c41b8-3f1e-4b2a-8c9d-123456789abc severed connectivity, election timeout was 1500ms on port 2379, and term incremented from 408 to 409.',
    },
]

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
for it in INCIDENTS:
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
    torch.cuda.reset_peak_memory_stats()
    try:
        g = generate(model, x, new, eos)
        row |= {"ttft_ms": round(g.ttft_ms), "decode_ms": round(g.decode_ms), "peak_vram_mb": torch.cuda.max_memory_allocated() >> 20}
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
    print(f"\n[{a.precision}/{a.attn}] {ds} {name[:30]} {row['status']}", {k: row.get(k) for k in ("prompt_tokens", "ttft_ms", "decode_ms", "peak_vram_mb", "stop_reason", "generated_tokens", "loop_equals_hf_generate", "qa_f1")})
    print(row.get("prediction", row.get("error")))
