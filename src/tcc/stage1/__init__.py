"""Stage 1: Prompt compression modules."""

from tcc.stage1.entities import extract_entities, EntitySpan
from tcc.stage1.ecahc import ecahc_compress, ECAHCConfig
from tcc.stage1.baselines import (
    truncate_first_k,
    truncate_last_k,
    random_sentence_drop,
)

__all__ = [
    "extract_entities",
    "EntitySpan",
    "ecahc_compress",
    "ECAHCConfig",
    "truncate_first_k",
    "truncate_last_k",
    "random_sentence_drop",
]
