"""Filter existing GRPO JSON data to remove samples with long prompts or targets."""
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(ROOT, "dataset")
INPUT_TRAIN = os.path.join(INPUT_DIR, "grpo_train_8k.json")
INPUT_EVAL = os.path.join(INPUT_DIR, "grpo_eval_1k.json")

OUTPUT_TRAIN = os.path.join(INPUT_DIR, "grpo_train_clean.json")
OUTPUT_EVAL = os.path.join(INPUT_DIR, "grpo_eval_clean.json")

MAX_PROMPT_CHARS = 3000
MAX_TARGET_LEN = 96
SEED = 3407


def parse_ts_len(target_str):
    """Count valid TS tokens in target."""
    import re
    TS_RE = re.compile(r"^###.*###$")
    tokens = target_str.split(" ")
    count = 0
    for t in tokens:
        t = t.strip()
        if TS_RE.match(t):
            count += 1
    return count


def filter_json(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    kept = []
    dropped_long_prompt = 0
    dropped_long_target = 0

    for s in samples:
        if len(s["prompt"]) > MAX_PROMPT_CHARS:
            dropped_long_prompt += 1
            continue

        target_len = s.get("target_len")
        if target_len is None:
            target_len = parse_ts_len(s["target"])

        if target_len > MAX_TARGET_LEN:
            dropped_long_target += 1
            continue

        kept.append(s)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False)

    lens = [s.get("target_len", parse_ts_len(s["target"])) for s in kept]
    print(f"{input_path} -> {output_path}")
    print(f"  total={len(samples)}, kept={len(kept)}, "
          f"dropped_long_prompt={dropped_long_prompt}, "
          f"dropped_long_target={dropped_long_target}")
    if lens:
        print(f"  target_len: min={min(lens)}, max={max(lens)}, mean={np.mean(lens):.1f}")
    return kept


if __name__ == "__main__":
    print("Filtering GRPO data (max_prompt_chars=3000, max_target_len=96)...")
    train = filter_json(INPUT_TRAIN, OUTPUT_TRAIN)
    eval = filter_json(INPUT_EVAL, OUTPUT_EVAL)
    print("\nDone.")
    print(f"  Train: {len(train)} samples -> {OUTPUT_TRAIN}")
    print(f"  Eval:  {len(eval)} samples -> {OUTPUT_EVAL}")
