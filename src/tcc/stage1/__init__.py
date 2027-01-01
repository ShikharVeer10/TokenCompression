"""Stage 1: prompt compression."""
from tcc.stage1.baselines import random_sentence_drop, truncate_first_k, truncate_last_k
from tcc.stage1.ecahc import ECAHCConfig, ecahc_compress
from tcc.stage1.entities import EntitySpan, extract_entities
from tcc.stage1.types import ScoredSpan, Stage1Result

__all__ = ["ECAHCConfig", "EntitySpan", "ScoredSpan", "Stage1Result", "ecahc_compress", "extract_entities",
           "random_sentence_drop", "truncate_first_k", "truncate_last_k"]
