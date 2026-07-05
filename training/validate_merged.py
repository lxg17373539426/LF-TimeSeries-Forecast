"""
Quick generation validation for the three merged models.
Loads each merged model on GPU, feeds a time-series forecast prompt,
checks that the output is a parseable ###value### sequence.
"""
import os
import sys
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from utils.tools import Serializer  # noqa: E402


def patch_phi3_cache_api(model):
    """phi-3.5-mini custom code uses old cache API names. Mirror the shims
    from grpo_train.py so generation works under transformers 4.56."""
    from transformers.cache_utils import Cache, DynamicCache

    def _seen_tokens(self):
        return self.get_seq_length()

    def _get_max_length(self):
        if hasattr(self, "get_max_cache_shape"):
            return self.get_max_cache_shape()
        return getattr(self, "max_cache_len", None)

    def _get_usable_length(self, new_seq_length=None, layer_idx=0):
        return self.get_seq_length(layer_idx)

    for cls in (Cache, DynamicCache):
        if not hasattr(cls, "seen_tokens"):
            cls.seen_tokens = property(_seen_tokens)
        if not hasattr(cls, "get_max_length"):
            cls.get_max_length = _get_max_length
        if not hasattr(cls, "get_usable_length"):
            cls.get_usable_length = _get_usable_length

MODELS = [
    ("pretrain", "outputs/merged/phi-3.5-mini-pretrain"),
    ("finetune", "outputs/merged/phi-3.5-mini-finetune"),
    ("grpo",     "outputs/merged/phi-3.5-mini-grpo"),
]

import json
with open(os.path.join(ROOT, "dataset/grpo_eval_clean.json")) as f:
    eval_data = json.load(f)
SAMPLE = eval_data[0]
PROMPT = SAMPLE["prompt"]
TARGET = SAMPLE["target"]
print(f"prompt tail: ...{PROMPT[-120:]!r}")
print(f"target head: {TARGET[:120]!r}")

TS_TOKEN_RE = re.compile(r"###(-?\d+\.\d+|Nan)###")


def validate(name, model_path):
    print(f"\n{'='*60}\n[{name}] loading {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    patch_phi3_cache_api(model)
    model.eval()

    inputs = tokenizer(PROMPT, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"[{name}] raw gen (first 200 chars): {gen[:200]!r}")

    tokens = TS_TOKEN_RE.findall(gen)
    print(f"[{name}] parsed {len(tokens)} TS tokens")
    if tokens:
        print(f"[{name}] first 5: {tokens[:5]}")
        print(f"[{name}] last 5:  {tokens[-5:]}")
        valid_rate = len(tokens) / max(len(gen.split()), 1)
        print(f"[{name}] approx valid_token_rate: {valid_rate:.3f}")
    else:
        print(f"[{name}] !! NO TS TOKENS PARSED")

    # try inverse-serialize
    serializer = Serializer(prec=4, time_sep=" ", time_flag="###", nan_flag="Nan")
    try:
        vals = serializer.inverse_serialize(gen)
        print(f"[{name}] inverse_serialize ok: {len(vals)} values, first 5: {vals[:5]}")
    except Exception as e:
        print(f"[{name}] inverse_serialize failed: {type(e).__name__}: {e}")

    del model
    torch.cuda.empty_cache()
    return gen, tokens


results = {}
for name, path in MODELS:
    gen, tokens = validate(name, path)
    results[name] = (gen, tokens)

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
for name, (gen, tokens) in results.items():
    print(f"  {name:10s}: {len(tokens):3d} TS tokens  | gen[:80]={gen[:80]!r}")
