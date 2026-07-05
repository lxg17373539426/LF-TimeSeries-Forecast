#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

code_path="$(cd "$(dirname "$0")/.." && pwd)"
model_path="${MODEL_PATH:-phi-3.5-mini}"
dataset_path="$code_path/dataset/ChatTime-1-Finetune-Prediction-51K.csv"
log_path="outputs/phi-3.5-mini-finetune-v2-log"
output_path="outputs/phi-3.5-mini-finetune-v2-lora"
pretrain_adapter_path="outputs/phi-3.5-mini-pretrain-lora"

lora_rank=16
lora_alpha=32
lora_dropout=0.00

max_seq_length=2048
num_train_epochs=2
per_device_train_batch_size=4
gradient_accumulation_steps=16
save_steps=500
save_strategy="steps"
logging_steps=10
max_steps=-1
dataset_num_proc=1

python "$code_path/training/finetune.py" \
  --code_path "$code_path" \
  --model_path "$model_path" \
  --dataset_path "$dataset_path" \
  --log_path "$log_path" \
  --output_path "$output_path" \
  --pretrain_adapter_path "$pretrain_adapter_path" \
  --max_seq_length $max_seq_length \
  --lora_rank $lora_rank \
  --lora_alpha $lora_alpha \
  --lora_dropout $lora_dropout \
  --num_train_epochs $num_train_epochs \
  --per_device_train_batch_size $per_device_train_batch_size \
  --gradient_accumulation_steps $gradient_accumulation_steps \
  --save_steps $save_steps \
  --save_strategy "$save_strategy" \
  --logging_steps $logging_steps \
  --max_steps $max_steps \
  --dataset_num_proc $dataset_num_proc \
  --load_in_4bit
