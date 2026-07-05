import argparse
import json
import os
import re
import sys

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import GRPOTrainer, GRPOConfig
from peft import PeftModel


def patch_transformers_cache_api():
    """Make older Phi3 remote code work with newer transformers Cache objects."""
    try:
        from transformers.cache_utils import Cache, DynamicCache
    except Exception:
        return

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


def patch_model_forward_for_grpo(model):
    base_model = model.base_model.model if hasattr(model, "base_model") else model
    old_forward = base_model.forward

    def forward_with_logits_to_keep(*args, logits_to_keep=None, **kwargs):
        outputs = old_forward(*args, **kwargs)
        if logits_to_keep is not None and hasattr(outputs, "logits"):
            outputs.logits = outputs.logits[:, -logits_to_keep:, :]
        return outputs

    base_model.forward = forward_with_logits_to_keep


def build_vocabulary(code_path):
    sys.path.append(code_path)
    from utils.tools import Discretizer, Serializer
    discretizer = Discretizer(low_limit=-1, high_limit=1, n_tokens=10002)
    serializer = Serializer(prec=4, time_sep=" ", time_flag="###", nan_flag="Nan")
    vocabulary = np.concatenate((discretizer.centers[1:-1], [np.nan])).reshape(-1, 1)
    vocabulary = np.array([serializer.serialize(i) for i in vocabulary])
    return vocabulary, serializer, discretizer


TS_TOKEN_RE = re.compile(r"^###.*###$")
RESPONSE_MARKER = "### Response:"


def parse_ts_tokens(text, serializer):
    """Extract and parse ###x.xxxx### tokens from text into a numpy array."""
    tokens = text.split(" ")
    values = []
    for t in tokens:
        t = t.strip()
        if TS_TOKEN_RE.match(t):
            inner = t[3:-3]
            if inner == "Nan":
                values.append(np.nan)
            else:
                try:
                    values.append(float(inner))
                except ValueError:
                    pass
    return np.array(values)


def completion_format_stats(text):
    tokens = [t.strip() for t in text.split(" ") if t.strip()]
    valid_tokens = [t for t in tokens if TS_TOKEN_RE.match(t)]
    noise_tokens = len(tokens) - len(valid_tokens)

    if RESPONSE_MARKER in text:
        noise_tokens += text.count(RESPONSE_MARKER) * 4

    repeat4 = 0.0
    if len(valid_tokens) >= 4:
        ngrams = [tuple(valid_tokens[i:i + 4]) for i in range(len(valid_tokens) - 3)]
        repeat4 = 1.0 - len(set(ngrams)) / max(len(ngrams), 1)

    return {
        "total_tokens": len(tokens),
        "valid_tokens": len(valid_tokens),
        "noise_tokens": noise_tokens,
        "valid_rate": len(valid_tokens) / max(len(tokens), 1),
        "noise_rate": noise_tokens / max(len(tokens), 1),
        "repeat4": repeat4,
    }


def forecast_reward_func(serializer):
    """Return a reward function for GRPO that evaluates forecast accuracy."""

    def reward(prompts, completions, **kwargs):
        targets = kwargs.get("target", kwargs.get("targets"))
        if targets is None:
            return [0.0] * len(completions)

        rewards = []
        for i, completion in enumerate(completions):
            target_str = targets[i] if i < len(targets) else ""

            stats = completion_format_stats(completion)
            pred_vals = parse_ts_tokens(completion, serializer)
            true_vals = parse_ts_tokens(target_str, serializer)

            if len(pred_vals) == 0:
                rewards.append(-1.0 - 0.5 * stats["noise_rate"])
                continue

            n = min(len(pred_vals), len(true_vals))
            if n == 0:
                rewards.append(-1.0)
                continue

            pred = pred_vals[:n]
            true = true_vals[:n]
            mask = ~(np.isnan(pred) | np.isnan(true))

            if mask.sum() == 0:
                rewards.append(-0.5 - 0.5 * stats["noise_rate"])
                continue

            p_v = pred[mask]
            t_v = true[mask]

            mae = float(np.mean(np.abs(p_v - t_v)))
            accuracy_reward = 0.4 * max(0.0, 1.0 - mae / 0.5)

            length_ratio = min(len(pred_vals), len(true_vals)) / max(len(true_vals), 1)
            length_reward = 0.1 * min(length_ratio, 1.0)

            format_reward = 0.3 * stats["valid_rate"]
            noise_penalty = 0.5 * stats["noise_rate"]
            repetition_penalty = 0.5 * stats["repeat4"]
            response_marker_penalty = 0.3 if RESPONSE_MARKER in completion else 0.0

            total_reward = accuracy_reward + length_reward + format_reward
            total_reward -= noise_penalty + repetition_penalty + response_marker_penalty
            rewards.append(float(total_reward))

        return rewards

    return reward


def main():
    patch_transformers_cache_api()

    parser = argparse.ArgumentParser()
    parser.add_argument("--code_path", type=str, default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--model_path", type=str, default="phi-3.5-mini")
    parser.add_argument("--pretrain_adapter", type=str, default="outputs/phi-3.5-mini-pretrain-lora")
    parser.add_argument("--finetune_adapter", type=str, default="outputs/phi-3.5-mini-finetune-v2-lora")
    parser.add_argument("--train_data", type=str, default="dataset/grpo_train_clean.json")
    parser.add_argument("--eval_data", type=str, default="dataset/grpo_eval_clean.json")
    parser.add_argument("--output_dir", type=str, default="outputs/phi-3.5-mini-grpo-log")
    parser.add_argument("--save_path", type=str, default="outputs/phi-3.5-mini-grpo-lora")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3e-6)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_completion_length", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--save_total_limit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 70)
    print("Step 1: Build vocabulary")
    print("=" * 70)
    vocabulary, serializer, discretizer = build_vocabulary(args.code_path)
    print(f"TS vocabulary size: {len(vocabulary)}")

    print("\n" + "=" * 70)
    print("Step 2: Load tokenizer from finetune adapter")
    print("=" * 70)
    tokenizer = AutoTokenizer.from_pretrained(args.finetune_adapter, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"Tokenizer vocab size: {len(tokenizer.get_vocab())}")
    EOS_TOKEN = tokenizer.eos_token

    print("\n" + "=" * 70)
    print("Step 3: Load base model + finetune LoRA")
    print("=" * 70)
    compute_dtype = torch.bfloat16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=args.load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    ) if args.load_in_4bit else None

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    new_vocab_size = len(tokenizer.get_vocab())
    if old_vocab_size != new_vocab_size:
        print(f"Resizing vocab: {old_vocab_size} -> {new_vocab_size}")
        model.resize_token_embeddings(new_vocab_size)

    print(f"Loading finetune-v2 LoRA: {args.finetune_adapter}")
    model = PeftModel.from_pretrained(model, args.finetune_adapter, is_trainable=True)
    patch_model_forward_for_grpo(model)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    print("Model loaded with finetune-v2 adapter (trainable)")

    print("\n" + "=" * 70)
    print("Step 4: Load GRPO dataset")
    print("=" * 70)
    with open(args.train_data, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    print(f"Train samples: {len(train_data)}")

    train_dataset = Dataset.from_list([
        {"prompt": s["prompt"], "target": s["target"]}
        for s in train_data
    ])
    print(f"Dataset columns: {train_dataset.column_names}")
    print(f"Example prompt tail: ...{train_dataset[0]['prompt'][-80:]}")
    print(f"Example target head: {train_dataset[0]['target'][:80]}")

    print("\n" + "=" * 70)
    print("Step 5: Configure GRPO training")
    print("=" * 70)
    config = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        beta=args.beta,
        temperature=args.temperature,
        bf16=True,
        seed=args.seed,
        gradient_checkpointing=True,
    )
    print(f"GRPOConfig:\n{config}")

    print("\n" + "=" * 70)
    print("Step 6: Create GRPOTrainer")
    print("=" * 70)
    reward_func = forecast_reward_func(serializer)
    trainer = GRPOTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        reward_funcs=reward_func,
        processing_class=tokenizer,
    )
    print("Trainer created.")

    print("\n" + "=" * 70)
    print("Step 7: Start GRPO training")
    print("=" * 70)
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"\nGPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved.\n")

    trainer_stats = trainer.train()

    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3)
    lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
    print(f"\n{trainer_stats.metrics['train_runtime']} seconds used for training.")
    print(f"{round(trainer_stats.metrics['train_runtime'] / 60, 2)} minutes used for training.")
    print(f"Peak reserved memory = {used_memory} GB.")
    print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
    print(f"Peak reserved memory % of max memory = {used_percentage} %.")
    print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.\n")

    print("\n" + "=" * 70)
    print("Step 8: Save GRPO adapter")
    print("=" * 70)
    os.makedirs(args.save_path, exist_ok=True)
    model.save_pretrained(args.save_path)
    tokenizer.save_pretrained(args.save_path)
    print(f"Saved to {args.save_path}")


if __name__ == "__main__":
    main()
