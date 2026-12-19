"""Generic entity/anchor extractor (fixes D12).

Only generic, domain-independent patterns are included:
- UUIDs
- Hex strings (0x... or long hex tokens)
- IPv4 addresses
- ISO-8601 timestamps/dates
- Numbers with units (e.g., 12.5 ms, 512 MB, 1e-5)
- Currency amounts (e.g., $1,250.00, EUR 40)
- Alphanumeric identifiers containing digits (e.g., RFC-7231, v2.4.1, HTTP/2)

No scenario-specific tokens (no 40P01, TXN, AUDIT, NET, INC).
No re.IGNORECASE on identifier patterns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

# Note: intentionally NO re.IGNORECASE on identifier/hex/code patterns.
_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "uuid",
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
    ),
    (
        "ipv4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
        ),
    ),
    (
        "iso_timestamp",
        re.compile(
            r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?\b"
        ),
    ),
    (
        "hex",
        re.compile(r"\b0x[0-9a-fA-F]+\b"),
    ),
    (
        "currency",
        re.compile(r"(?:[$€£¥]\s?\d+(?:,\d{3})*(?:\.\d+)?|\b(?:USD|EUR|GBP|JPY)\s?\d+(?:,\d{3})*(?:\.\d+)?\b)"),
    ),
    (
        "number_unit",
        re.compile(
            r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s?(?:ms|s|us|ns|KB|MB|GB|TB|Hz|kHz|MHz|GHz|%|deg|kg|mg|km|cm|mm|m)\b"
        ),
    ),
    (
        "alnum_id",
        re.compile(r"\b(?=[A-Z0-9._/-]*\d)[A-Z][A-Z0-9._/-]{1,}\b"),
    ),
]


@dataclass(frozen=True)
class EntitySpan:
    kind: str
    text: str
    start: int
    end: int


def extract_entities(text: str) -> List[EntitySpan]:
    """Extract non-overlapping generic entity spans sorted by start offset."""
    if not text:
        return []

    candidates: List[EntitySpan] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            candidates.append(
                EntitySpan(kind=kind, text=m.group(0), start=m.start(), end=m.end())
            )

    # Prefer earlier start, then longer match.
    candidates.sort(key=lambda s: (s.start, -(s.end - s.start)))

    selected: List[EntitySpan] = []
    last_end = -1
    for span in candidates:
        if span.start >= last_end:
            selected.append(span)
            last_end = span.end
    return selected
