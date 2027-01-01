"""Checks the pilot rules on made-up scores (never results)."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_pilot as ap  # noqa: E402

from tcc.pipeline import Condition  # noqa: E402


def rows(gain=0.0, oom=False):
    out = []
    for ds in ap.DATASETS:
        for i in range(20):
            for c in ap.CONDITIONS:
                f1 = 0.3 + 0.01 * (i % 5) + (gain * (1 + i % 3) if c == "coupled" else 0)
                out.append({"config_hash": "x", "git_sha": "y", "dataset": ds, "example_id": str(i), "condition": c,
                            "status": "ok", "metrics": {"qa_f1": f1}})
    if oom:
        out[0] = {**out[0], "status": "oom", "metrics": None}
    return out


def decision(r):
    d, _ = ap.load(r)
    return ap.decide(ap.compare(d, "coupled", "decoupled"), ap.compare(d, "coupled", "shuffled"))


def test_decisions():
    assert decision(rows(0.1)) == "GO"
    assert decision(rows(0.0)) == "STOP"
    assert decision(rows(-0.1)) == "STOP"
    assert ap.decide((0.03, -0.01, 0.07), (0.1, 0.05, 0.2)) == "INCONCLUSIVE"
    assert ap.decide((0.03, 0.01, 0.07), (0.0, -0.05, 0.2)) == "INCONCLUSIVE"


def test_oom_drops_the_whole_example_and_partial_runs_are_refused():
    d, dropped = ap.load(rows(oom=True))
    assert dropped == 1 and len(d["qasper"]["coupled"]) == 19
    with pytest.raises(ValueError):
        ap.load(rows()[:-1])
    with pytest.raises(ValueError):
        ap.load(rows() + rows()[:1])


def test_config_matches_rules_and_only_the_prior_differs():
    cfg = yaml.safe_load((ROOT / "configs/pilot_coupling.yaml").read_text("utf-8"))
    c = {x["name"]: Condition(**x) for x in cfg["conditions"]}
    assert tuple(c) == ap.CONDITIONS and tuple(cfg["datasets"]) == ap.DATASETS
    assert len({(c[n].stage1, c[n].retention, c[n].kv_budget) for n in ("decoupled", "coupled", "shuffled")}) == 1
    assert c["coupled"].gamma == c["shuffled"].gamma == 0.2 and c["decoupled"].gamma == 0
