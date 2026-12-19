"""Evaluation metrics, provenance enforcement, and statistical helpers."""

from tcc.eval.provenance import REQUIRED_PROVENANCE_FIELDS, validate_row_provenance, write_jsonl_row
from tcc.eval.metrics import normalize_answer, qa_f1_score, qa_f1_max, exact_match_score, rouge_l_f1

__all__ = [
    "REQUIRED_PROVENANCE_FIELDS",
    "validate_row_provenance",
    "write_jsonl_row",
    "normalize_answer",
    "qa_f1_score",
    "qa_f1_max",
    "exact_match_score",
    "rouge_l_f1",
]
