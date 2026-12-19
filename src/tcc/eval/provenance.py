"""Strict provenance enforcement for result rows (Step 0).

Every result row written to results/ must include full provenance metadata
and code_path == "gpu_real". Writing a row missing any required field fails
loudly with ValueError.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

REQUIRED_PROVENANCE_FIELDS = (
    "git_sha",
    "config_hash",
    "model_revision",
    "dataset_revision",
    "gpu_name",
    "seed",
    "timestamp_utc",
    "code_path",
)


def validate_row_provenance(row: Dict[str, Any]) -> None:
    """Validate that a result row carries all required provenance fields."""
    missing = [k for k in REQUIRED_PROVENANCE_FIELDS if k not in row or row[k] in (None, "")]
    if missing:
        raise ValueError(f"Result row missing required provenance fields: {missing}")
    if row["code_path"] != "gpu_real":
        raise ValueError(
            f"Invalid code_path='{row['code_path']}'. Only 'gpu_real' is permitted in results/."
        )


def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    """Validate provenance and append a JSONL row to path."""
    validate_row_provenance(row)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
