import argparse
import builtins
import os
import sys

import unsloth
import numpy as np
import torch

# Workaround for safetensors 0.8.x: its C extension sets
# `safe_open.__module__ = "builtins"` but never injects it into the builtins
# namespace, so dill/pickle fails with "Can't pickle builtins.safe_open" when
# the Trainer checkpoints state. Register it explicitly here.
try:
    import safetensors  # noqa: E402
    if not hasattr(builtins, "safe_open"):
        builtins.safe_open = safetensors.safe_open
except Exception:
    pass

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel, is_bfloat16_supported

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--code_path", type=str, required=True, default=None)
    parser.add_argument("--model_path", type=str, required=True, default=None)
    parser.add_argument("--dataset_path", type=str, required=True, default=None)
    parser.add_argument("--log_path", type=str, required=True, default=None)
    parser.add_argument("--output_path", type=str, required=True, default=None)

    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)

    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.00)
    parser.add_argument("--random_seed", type=int, default=3407)

    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=64)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--save_steps", type=int, default=2)
    parser.add_argument("--save_strategy", type=str, default="steps")
    parser.add_argument("--logging_steps", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--dataset_num_proc", type=int, default=4)
    parser.add_argument("--max_train_samples", type=int, default=None)

    parser.add_argument("--pretrain_adapter_path", type=str, default=None,
                        help="Path to the pretrained LoRA adapter to continue training from.")
    parser.add_argument("--save_merged", action="store_true", default=False,
                        help="If set, save a merged full model; otherwise save the LoRA adapter.")

    args = parser.parse_args()

    sys.path.append(args.code_path)
    from utils.tools import Discretizer, Serializer

    # construct vocabulary (must match pretrain stage)
    discretizer = Discretizer(low_limit=-1, high_limit=1, n_tokens=10002)
    serializer = Serializer(prec=4, time_sep=" ", time_flag="###", nan_flag="Nan")

    vocabulary = np.concatenate((discretizer.centers[1:-1], [np.nan])).reshape(-1, 1)
    vocabulary = np.array([serializer.serialize(i) for i in vocabulary])
    print(f"\nVocabulary: \n{vocabulary}\n")

    # load tokenizer: prefer the pretrained adapter's tokenizer, fall back to base model
    if args.pretrain_adapter_path is not None and os.path.isdir(args.pretrain_adapter_path):
        tok_src = args.pretrain_adapter_path
        print(f"Loading tokenizer from pretrained adapter: {tok_src}")
    else:
        tok_src = args.model_path
        print(f"Loading tokenizer from base model: {tok_src}")
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"Old model pieces: {len(tokenizer.get_vocab())}")

    # ensure time-series tokens exist in tokenizer (idempotent if already present)
    tokenizer.add_tokens(vocabulary.tolist())
    print(f"New model pieces: {len(tokenizer.get_vocab())}")

    EOS_TOKEN = tokenizer.eos_token

    # load base model and resize vocab
    model, _ = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
        resize_model_vocab=len(tokenizer.get_vocab()),
    )

    # attach pretrained LoRA adapter (trainable) instead of creating a new one
    if args.pretrain_adapter_path is not None:
        from peft import PeftModel
        print(f"\nLoading pretrained LoRA adapter from {args.pretrain_adapter_path} (trainable=True)")
        model = PeftModel.from_pretrained(model, args.pretrain_adapter_path, is_trainable=True)
        # re-enable training utilities on the wrapped model
        FastLanguageModel.for_training(model)
    else:
        print("\nNo pretrained adapter provided; creating a new LoRA.")
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", ],
            modules_to_save=["embed_tokens", "lm_head", ],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.random_seed,
            max_seq_length=args.max_seq_length,
        )

    # load dataset
    def formatting_func(example):
        return example["text"] + EOS_TOKEN

    print(f"\nLoading dataset in {args.dataset_path}")
    if os.path.isfile(args.dataset_path):
        extension = os.path.splitext(args.dataset_path)[1].lstrip(".")
        dataset = load_dataset(extension, data_files=args.dataset_path, split="train")
    else:
        dataset = load_dataset(args.dataset_path, split="train")
    if args.max_train_samples is not None:
        dataset = dataset.select(range(min(args.max_train_samples, len(dataset))))
    print(f"Dataset size: {len(dataset)}")
    print(f"Dataset example: \n{dataset[0]['text'][:500]}\n")

    # train model
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=args.dataset_num_proc,
        packing=False,
        formatting_func=formatting_func,
        args=SFTConfig(
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.num_train_epochs,
            weight_decay=0.01,
            warmup_ratio=0.05,
            max_grad_norm=1.0,
            learning_rate=2e-4,
            logging_strategy="steps",
            logging_steps=args.logging_steps,
            save_strategy=args.save_strategy,
            save_steps=args.save_steps,
            max_steps=args.max_steps,
            save_total_limit=1,
            logging_first_step=True,
            optim="adamw_8bit",
            lr_scheduler_type="cosine",
            seed=args.random_seed,
            output_dir=args.log_path,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
        ),
    )

    # title Show current memory stats
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"\nGPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved.\n")

    trainer_stats = trainer.train()

    # title Show final memory and time stats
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

    # save model and tokenizer
    if args.save_merged:
        print(f"\nSaving merged model to {args.output_path}")
        model.save_pretrained_merged(args.output_path, tokenizer)
    else:
        print(f"\nSaving LoRA adapter to {args.output_path}")
        os.makedirs(args.output_path, exist_ok=True)
        model.save_pretrained(args.output_path)
        tokenizer.save_pretrained(args.output_path)
