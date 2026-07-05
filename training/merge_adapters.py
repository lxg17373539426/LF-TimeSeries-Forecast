"""
Merge the three LoRA adapters into full standalone phi-3.5-mini models
for upload to ModelScope.

KEY INSIGHT (verified from training scripts):
  finetune.py loads the pretrain LoRA with is_trainable=True and CONTINUES
  training the SAME LoRA on finetune data. grpo_train.py does the same with
  the finetune-v2 LoRA. So each adapter is a self-contained snapshot of the
  LoRA after its respective training stage — the LoRA A/B matrices and the
  modules_to_save (embed_tokens, lm_head) already contain the CUMULATIVE
  weights from all prior stages.

  Therefore each merged model = base + that stage's LoRA (NOT stacked).

Three merged outputs:
    merged/phi-3.5-mini-pretrain = base + pretrain LoRA
    merged/phi-3.5-mini-finetune = base + finetune-v2 LoRA
    merged/phi-3.5-mini-grpo     = base + grpo LoRA
"""
import argparse
import gc
import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("MODEL_PATH", "phi-3.5-mini")
ADAPTERS = [
    ("pretrain", "outputs/phi-3.5-mini-pretrain-lora"),
    ("finetune", "outputs/phi-3.5-mini-finetune-v2-lora"),
    ("grpo",     "outputs/phi-3.5-mini-grpo-lora"),
]
OUT_DIR = "outputs/merged"
TARGET_VOCAB = 42012  # 32064 base + 9948 time-series tokens


def load_base_and_tokenizer(adapter_path):
    """Load a fresh base model copy + tokenizer (from the adapter, which has TS tokens)."""
    print("[1] Loading tokenizer from adapter (has TS tokens)")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    assert len(tokenizer.get_vocab()) == TARGET_VOCAB, \
        f"tokenizer vocab {len(tokenizer.get_vocab())} != {TARGET_VOCAB}"

    print("[2] Loading base model on CPU in bf16")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    old = model.get_input_embeddings().weight.shape[0]
    if old != TARGET_VOCAB:
        print(f"[3] Resizing embeddings: {old} -> {TARGET_VOCAB}")
        model.resize_token_embeddings(TARGET_VOCAB)
    print(f"    embed shape now: {tuple(model.get_input_embeddings().weight.shape)}")
    return model, tokenizer


def merge_one(model, adapter_path, label):
    print(f"\n>>> Loading {label} LoRA: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    print(f"    loaded; merging ...")
    model = model.merge_and_unload()
    print(f"    merged; type={type(model).__name__}")
    assert not getattr(model, "peft_config", None), "adapter still present after merge"
    return model


def save_model(model, tokenizer, out_path):
    os.makedirs(out_path, exist_ok=True)
    print(f"[save] writing to {out_path}")
    model.save_pretrained(out_path, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(out_path)
    # copy custom phi3 code files (needed by trust_remote_code)
    for fname in ("modeling_phi3.py", "configuration_phi3.py"):
        src = os.path.join(BASE_MODEL, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out_path, fname))
    print(f"[save] done. files:")
    for f in sorted(os.listdir(out_path)):
        p = os.path.join(out_path, f)
        sz = os.path.getsize(p) / 1024 / 1024 / 1024
        print(f"    {f}  ({sz:.2f} GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["pretrain", "finetune", "grpo", "all"],
                    default="all")
    args = ap.parse_args()

    targets = []
    for name, path in ADAPTERS:
        if args.which == "all" or args.which == name:
            targets.append((name, path))

    for name, adapter_path in targets:
        print(f"\n{'='*60}")
        print(f"  Merging: {name}")
        print(f"{'='*60}")
        model, tokenizer = load_base_and_tokenizer(adapter_path)
        model = merge_one(model, adapter_path, name)
        save_model(model, tokenizer, os.path.join(OUT_DIR, f"phi-3.5-mini-{name}"))
        del model
        gc.collect()
        print(f"  (freed model for next iteration)")

    print("\n=== All merges complete ===")


if __name__ == "__main__":
    main()
