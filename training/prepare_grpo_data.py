import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from utils.tools import Serializer

INPUT_PATH = os.path.join(ROOT, "dataset", "ChatTime-1-Finetune-Prediction-51K.csv")
OUTPUT_DIR = os.path.join(ROOT, "dataset")
TRAIN_PATH = os.path.join(OUTPUT_DIR, "grpo_train_clean.json")
EVAL_PATH = os.path.join(OUTPUT_DIR, "grpo_eval_clean.json")

N_TRAIN = 8000
N_EVAL = 1000
SEED = 3407

RESPONSE_MARKER = "### Response:"


def build_grpo_dataset(
    input_path=INPUT_PATH,
    train_path=TRAIN_PATH,
    eval_path=EVAL_PATH,
    n_train=N_TRAIN,
    n_eval=N_EVAL,
    max_prompt_chars=3000,
    max_target_len=96,
    seed=SEED,
):
    serializer = Serializer()
    samples = []
    stats = {
        "seen": 0,
        "kept": 0,
        "dropped_no_marker": 0,
        "dropped_empty_target": 0,
        "dropped_parse_error": 0,
        "dropped_zero_len": 0,
        "dropped_long_prompt": 0,
        "dropped_long_target": 0,
    }

    print(f"Reading {input_path}...")
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stats["seen"] += 1
            text = row.get("text", "")
            idx = text.find(RESPONSE_MARKER)
            if idx < 0:
                stats["dropped_no_marker"] += 1
                continue
            prompt = text[:idx + len(RESPONSE_MARKER)]
            target = text[idx + len(RESPONSE_MARKER):].strip()

            if len(target) == 0:
                stats["dropped_empty_target"] += 1
                continue

            if len(prompt) > max_prompt_chars:
                stats["dropped_long_prompt"] += 1
                continue

            try:
                vals = serializer.inverse_serialize(target)
            except Exception:
                stats["dropped_parse_error"] += 1
                continue

            if len(vals) == 0:
                stats["dropped_zero_len"] += 1
                continue

            if len(vals) > max_target_len:
                stats["dropped_long_target"] += 1
                continue

            samples.append({
                "prompt": prompt,
                "target": target,
                "target_len": int(len(vals)),
            })
            stats["kept"] += 1

    print(f"Total valid samples: {len(samples)}")

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(samples))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:n_train + n_eval]

    train_samples = [samples[int(i)] for i in train_idx]
    eval_samples = [samples[int(i)] for i in eval_idx]

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_samples, f, ensure_ascii=False)
    print(f"Train set: {len(train_samples)} samples -> {train_path}")

    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_samples, f, ensure_ascii=False)
    print(f"Eval set: {len(eval_samples)} samples -> {eval_path}")

    train_lens = [s["target_len"] for s in train_samples]
    if train_lens:
        print(f"\nTrain target_len stats: min={min(train_lens)}, max={max(train_lens)}, mean={np.mean(train_lens):.1f}")
    print(f"Filter stats: {json.dumps(stats, ensure_ascii=False)}")
    print("Done.")
    return stats


def main():
    build_grpo_dataset()


if __name__ == "__main__":
    main()
