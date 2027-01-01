"""Scoring and provenance. The only package code that reads references."""
from tcc.eval.metrics import METRICS, exact_match_score, normalize_answer, qa_f1_score, rouge_l_f1, score
from tcc.eval.provenance import REQUIRED_PROVENANCE_FIELDS, validate_row_provenance, write_jsonl_row

__all__ = ["METRICS", "REQUIRED_PROVENANCE_FIELDS", "exact_match_score", "normalize_answer", "qa_f1_score",
           "rouge_l_f1", "score", "validate_row_provenance", "write_jsonl_row"]
