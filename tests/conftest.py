import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

REF = Path(__file__).parent / "reference"
torch.set_num_threads(2)


def load_reference(name):
    for m in ("jieba", "fuzzywuzzy"):  # only needed by metrics we do not use
        if m not in sys.modules and importlib.util.find_spec(m) is None:
            sys.modules[m] = types.SimpleNamespace(fuzz=None)
    spec = importlib.util.spec_from_file_location("ref_" + name, REF / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session", params=["qwen2", "llama"])
def model(request):
    torch.manual_seed(0)
    kw = dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8,
              num_key_value_heads=2, max_position_embeddings=8192, eos_token_id=299, bos_token_id=None, pad_token_id=0)
    cls, cfg = (Qwen2ForCausalLM, Qwen2Config) if request.param == "qwen2" else (LlamaForCausalLM, LlamaConfig)
    return cls(cfg(**kw, attn_implementation="sdpa")).eval()


@pytest.fixture(scope="session")
def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t)
    tok.chat_template = "{% for m in messages %}<u>{{ m['content'] | trim }}</u>{% endfor %}<a>"
    return tok
