import csv
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reward_penalizes_noise_and_response_marker():
    grpo_train = load_module(ROOT / "training" / "grpo_train.py", "grpo_train_for_test")
    _, serializer, _ = grpo_train.build_vocabulary(str(ROOT))
    reward_fn = grpo_train.forecast_reward_func(serializer)

    target = "###0.1001### ###0.2001### ###0.3001###"
    clean = "###0.1001### ###0.2001### ###0.3001###"
    noisy = "###0.1001### ever ### Response: ###0.2001### garbage ###0.3001###"

    clean_reward, noisy_reward = reward_fn(["p", "p"], [clean, noisy], target=[target, target])

    assert clean_reward > noisy_reward
    assert noisy_reward < 0.5


def test_reward_penalizes_repetition_after_matching_prefix():
    grpo_train = load_module(ROOT / "training" / "grpo_train.py", "grpo_train_for_test_repetition")
    _, serializer, _ = grpo_train.build_vocabulary(str(ROOT))
    reward_fn = grpo_train.forecast_reward_func(serializer)

    target = " ".join(["###0.1001###", "###0.2001###", "###0.3001###", "###0.4001###"])
    clean = target
    repeated = " ".join(["###0.1001###"] * 12)

    clean_reward, repeated_reward = reward_fn(["p", "p"], [clean, repeated], target=[target, target])

    assert clean_reward > repeated_reward
    assert repeated_reward < 0.4


def test_prepare_grpo_filters_long_prompt_and_target(tmp_path):
    prepare = load_module(ROOT / "training" / "prepare_grpo_data.py", "prepare_grpo_for_test")

    input_path = tmp_path / "input.csv"
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    short_prompt = "### Instruction:\nPredict.\n\n### Input:\n###0.1001###\n\n### Response:"
    long_prompt = "x" * 5000 + "### Response:"
    short_target = "###0.1001### ###0.2001###"
    long_target = " ".join(["###0.1001###"] * 120)

    with input_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text"])
        writer.writeheader()
        writer.writerow({"text": short_prompt + "\n" + short_target})
        writer.writerow({"text": long_prompt + "\n" + short_target})
        writer.writerow({"text": short_prompt + "\n" + long_target})

    train_path = output_dir / "train.json"
    eval_path = output_dir / "eval.json"
    stats = prepare.build_grpo_dataset(
        input_path=str(input_path),
        train_path=str(train_path),
        eval_path=str(eval_path),
        n_train=10,
        n_eval=10,
        max_prompt_chars=3000,
        max_target_len=96,
        seed=1,
    )

    train_samples = json.loads(train_path.read_text(encoding="utf-8"))
    eval_samples = json.loads(eval_path.read_text(encoding="utf-8"))

    assert stats["kept"] == 1
    assert stats["dropped_long_prompt"] == 1
    assert stats["dropped_long_target"] == 1
    assert len(train_samples) + len(eval_samples) == 1
    assert (train_samples + eval_samples)[0]["target_len"] == 2
