"""Official task prompt inside the model's chat template, with context offsets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from tcc.data.longbench import PROMPTS


@dataclass(frozen=True)
class Prompt:
    text: str
    input_ids: List[int]
    offsets: List[Tuple[int, int]]
    context_start: int


def build_prompt(tokenizer, dataset: str, context: str, question: str) -> Prompt:
    before, after = PROMPTS[dataset].split("{context}")
    user = before + context + after.replace("{input}", question)
    text = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    at = text.find(user.strip())
    if at < 0:
        raise ValueError("Chat template altered the task prompt")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return Prompt(text, enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]], at + len(before.lstrip()))
