#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

code_path="$(cd "$(dirname "$0")/.." && pwd)"
model_path="${MODEL_PATH:-phi-3.5-mini}"
pretrain_adapter="outputs/phi-3.5-mini-pretrain-lora"
finetune_adapter="outputs/phi-3.5-mini-finetune-v2-lora"
train_data="$code_path/dataset/grpo_train_8k.json"
eval_data="$code_path/dataset/grpo_eval_1k.json"
output_dir="outputs/phi-3.5-mini-grpo-log"
save_path="outputs/phi-3.5-mini-grpo-lora"

max_seq_length=2048
num_train_epochs=1
per_device_train_batch_size=16
gradient_accumulation_steps=8
num_generations=4
learning_rate=5e-6
max_prompt_length=1800
max_completion_length=128
beta=0.01
temperature=0.7
logging_steps=10
save_steps=200
save_total_limit=3

python "$code_path/training/grpo_train.py" \
  --code_path "$code_path" \
  --model_path "$model_path" \
  --pretrain_adapter "$pretrain_adapter" \
  --finetune_adapter "$finetune_adapter" \
  --train_data "$train_data" \
  --eval_data "$eval_data" \
  --output_dir "$output_dir" \
  --save_path "$save_path" \
  --max_seq_length $max_seq_length \
  --num_train_epochs $num_train_epochs \
  --per_device_train_batch_size $per_device_train_batch_size \
  --gradient_accumulation_steps $gradient_accumulation_steps \
  --num_generations $num_generations \
  --learning_rate $learning_rate \
  --max_prompt_length $max_prompt_length \
  --max_completion_length $max_completion_length \
  --beta $beta \
  --temperature $temperature \
  --logging_steps $logging_steps \
  --save_steps $save_steps \
  --save_total_limit $save_total_limit \
  --load_in_4bit
