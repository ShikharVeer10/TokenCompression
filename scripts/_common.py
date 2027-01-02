import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def excluded_ids(cfg):
    """(dataset, example_id) pairs already used by the results file named in cfg["exclude"]."""
    if "exclude" not in cfg:
        return set()
    ids = {(r["dataset"], r["example_id"]) for r in read_jsonl(ROOT / cfg["exclude"])}
    if not ids:
        raise ValueError("The exclude file has no rows")
    return ids
