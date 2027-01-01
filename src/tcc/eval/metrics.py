"""Standard QA / summarization metrics matching LongBench conventions."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Sequence


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation, remove English articles, and collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / float(len(pred_tokens))
    recall = num_same / float(len(gold_tokens))
    return 2.0 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, ground_truth: str) -> float:
    """LongBench's ROUGE-L: the `rouge` package on raw text; empty input scores 0."""
    from rouge import Rouge

    try:
        return Rouge().get_scores([prediction], [ground_truth], avg=True)["rouge-l"]["f"]
    except ValueError:  # the package raises this for an empty hypothesis or reference
        return 0.0


METRICS = {"qa_f1": qa_f1_score, "rouge_l": rouge_l_f1}


def score(metric: str, prediction: str, references: Sequence[str]) -> float:
    """Official LongBench rule: best score over all references."""
    if not references:
        raise ValueError("references must be non-empty")
    return max(METRICS[metric](prediction, r) for r in references)
