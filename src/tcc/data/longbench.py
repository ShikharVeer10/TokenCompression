"""LongBench loader. Pinned archive, checksum, count check, official prompts.

References are returned separately from InferenceInput, so inference code
never receives them.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

REPO = "zai-org/LongBench"
REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
ARCHIVE_SHA256 = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"

EXPECTED_COUNTS = {"qasper": 200, "hotpotqa": 200, "musique": 200, "multifieldqa_en": 150, "gov_report": 200}
MAX_NEW_TOKENS = {"qasper": 128, "hotpotqa": 32, "musique": 32, "multifieldqa_en": 64, "gov_report": 512}
METRIC = {"qasper": "qa_f1", "hotpotqa": "qa_f1", "musique": "qa_f1", "multifieldqa_en": "qa_f1", "gov_report": "rouge_l"}

# Verbatim from THUDM/LongBench@2e00731f LongBench/config/dataset2prompt.json
PROMPTS = {
    "qasper": 'You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:',
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
}
PROMPTS["musique"] = PROMPTS["hotpotqa"]  # identical in the official file


@dataclass(frozen=True)
class InferenceInput:
    """Everything inference may see. Deliberately has no reference field."""

    dataset: str
    example_id: str
    context: str
    question: str

    @property
    def context_sha256(self) -> str:
        return hashlib.sha256(self.context.encode("utf-8")).hexdigest()


def fetch_archive() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, "data.zip", repo_type="dataset", revision=REVISION))


def verify_archive(path: str | Path) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"LongBench archive checksum mismatch: {path}")


def load_longbench(dataset: str, archive: str | Path) -> Tuple[List[InferenceInput], Dict[str, List[str]]]:
    """Return (inputs, references by example id). Raises on any mismatch."""
    if dataset not in EXPECTED_COUNTS:
        raise KeyError(f"Unsupported LongBench task: {dataset}")
    verify_archive(archive)
    with zipfile.ZipFile(archive) as zf:
        raw = zf.read(f"data/{dataset}.jsonl").decode("utf-8")
    rows = [json.loads(line) for line in raw.split("\n") if line.strip()]
    if len(rows) != EXPECTED_COUNTS[dataset]:
        raise ValueError(f"{dataset}: expected {EXPECTED_COUNTS[dataset]} rows, got {len(rows)}")
    inputs, refs = [], {}
    for r in rows:
        if not r["context"].strip() or not r["answers"]:
            raise ValueError(f"{dataset}/{r['_id']}: empty context or references")
        if r["_id"] in refs:
            raise ValueError(f"{dataset}: duplicate id {r['_id']}")
        inputs.append(InferenceInput(dataset, r["_id"], r["context"], r["input"]))
        refs[r["_id"]] = list(r["answers"])
    return inputs, refs
