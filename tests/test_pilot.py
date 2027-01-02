"""Checks the pilot rules on made-up scores (never results)."""
import hashlib
import json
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


def main_rows(cfg, counts, gain=0.0):
    sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    return [{"config_hash": sha, "git_sha": "y", "dataset": ds, "example_id": f"new{i}", "condition": c["name"], "status": "ok",
             "metrics": {"qa_f1": 0.3 + 0.01 * (i % 5) + (gain * (1 + i % 3) if c["name"] == "ecahc_snapkv_512" else 0)}}
            for ds in cfg["datasets"] for i in range(counts[ds] - 20) for c in cfg["conditions"]]


def test_main_config_and_analysis(capsys):
    cfg = yaml.safe_load((ROOT / "configs/main_qwen.yaml").read_text("utf-8"))
    c = {x["name"]: Condition(**x) for x in cfg["conditions"]}
    assert len(c) == len(cfg["conditions"]) and {n for p in cfg["primary"] + cfg["secondary"] for n in p} <= set(c)
    used = ap.excluded_ids(cfg)
    assert len(used) == 80 and sum(d == "musique" for d, _ in used) == 20
    counts = dict.fromkeys(cfg["datasets"], 30)
    good = main_rows(cfg, counts, 0.1)
    ap.analyze_config(good, cfg, counts)
    out = capsys.readouterr().out
    assert "ecahc_snapkv_512 - snapkv_512: +0.1" in out and out.count("-> better") == 2 and out.count("-> inconclusive") == 5
    with pytest.raises(ValueError, match="not complete"):
        ap.analyze_config(good[:-1], cfg, counts)
    with pytest.raises(ValueError, match="excluded"):
        ds, ex = sorted(used)[0]
        ap.analyze_config(good + [{**good[0], "dataset": ds, "example_id": ex}], cfg, counts)
    with pytest.raises(ValueError, match="config"):
        ap.analyze_config(good, {**cfg, "seed": 1}, counts)


def test_second_model_uses_the_same_settings():
    a, b = (yaml.safe_load((ROOT / f"configs/main_{m}.yaml").read_text("utf-8")) for m in ("qwen", "llama"))
    assert a.pop("model") != b.pop("model") and a.pop("model_revision") != b.pop("model_revision") and a == b


def test_holm():
    assert ap.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
