import argparse, builtins, json, os, re, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

try:
    import safetensors
    if not hasattr(builtins, "safe_open"):
        builtins.safe_open = safetensors.safe_open
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def patch_transformers_cache_api():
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


def build_vocabulary(code_path):
    sys.path.append(code_path)
    from utils.tools import Discretizer, Serializer
    discretizer = Discretizer(low_limit=-1, high_limit=1, n_tokens=10002)
    serializer = Serializer(prec=4, time_sep=" ", time_flag="###", nan_flag="Nan")
    vocabulary = np.concatenate((discretizer.centers[1:-1], [np.nan])).reshape(-1, 1)
    vocabulary = np.array([serializer.serialize(i) for i in vocabulary])
    return vocabulary, serializer, discretizer


TS_TOKEN_RE = re.compile(r"^###.*###$")


def valid_token_rate(text, serializer):
    tokens = text.split(" ")
    valid = 0
    nan_count = 0
    oob = 0
    for t in tokens:
        t = t.strip()
        if t == "":
            continue
        if TS_TOKEN_RE.match(t):
            valid += 1
            inner = t[3:-3]
            if inner == "Nan":
                nan_count += 1
            else:
                try:
                    v = float(inner)
                    if v < -1.0001 or v > 1.0001:
                        oob += 1
                except ValueError:
                    oob += 1
    total = len([t for t in tokens if t.strip() != ""])
    return {"total": total, "valid": valid, "valid_rate": valid / max(total, 1),
            "nan_count": nan_count, "out_of_range": oob}


def repetition_rate(text, n=4):
    tokens = [t for t in text.split(" ") if t.strip() != ""]
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - len(set(ngrams)) / len(ngrams)


def distinct_rate(text, n=2):
    tokens = [t for t in text.split(" ") if t.strip() != ""]
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def parse_ts_tokens(text):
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


def forecast_metrics(pred_text, true_text):
    pred_vals = parse_ts_tokens(pred_text)
    true_vals = parse_ts_tokens(true_text)
    metrics = {"pred_len": len(pred_vals), "true_len": len(true_vals), "parsed": len(pred_vals) > 0}
    if len(pred_vals) > 0 and len(true_vals) > 0:
        n = min(len(pred_vals), len(true_vals))
        p = pred_vals[:n]
        t = true_vals[:n]
        mask = ~(np.isnan(p) | np.isnan(t))
        if mask.sum() > 0:
            p_v = p[mask]
            t_v = t[mask]
            mae = float(np.mean(np.abs(p_v - t_v)))
            mse = float(np.mean((p_v - t_v) ** 2))
            rmse = float(np.sqrt(mse))
            smape = float(np.mean(2 * np.abs(p_v - t_v) / (np.abs(p_v) + np.abs(t_v) + 1e-8)))
            metrics.update({"mae": mae, "mse": mse, "rmse": rmse, "smape": smape, "matched": int(mask.sum())})
        else:
            metrics.update({"mae": None, "mse": None, "rmse": None, "smape": None, "matched": 0})
    else:
        metrics.update({"mae": None, "mse": None, "rmse": None, "smape": None, "matched": 0})
    return metrics


def build_prompt_from_sample(text):
    idx = text.find("### Response:")
    if idx < 0:
        return text, ""
    prompt = text[:idx + len("### Response:")]
    response = text[idx + len("### Response:"):].strip()
    return prompt, response


def load_model(model_path, adapter_path, max_seq_length, load_in_4bit, vocab_size):
    compute_dtype = torch.bfloat16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    ) if load_in_4bit else None

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    if old_vocab_size != vocab_size:
        model.resize_token_embeddings(vocab_size)

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)

    model.eval()
    return model


def generate_continuation(model, tokenizer, prompt, max_new_tokens=128, device="cuda"):
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1800).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
    return gen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code_path", type=str, default=ROOT)
    parser.add_argument("--model_path", type=str, default="phi-3.5-mini")
    parser.add_argument("--finetune_adapter", type=str, default="outputs/phi-3.5-mini-finetune-v2-lora")
    parser.add_argument("--grpo_adapter", type=str, default="outputs/phi-3.5-mini-grpo-lora")
    parser.add_argument("--dataset_path", type=str, default=os.path.join(ROOT, "dataset", "ChatTime-1-Finetune-100K.csv"))
    parser.add_argument("--report_path", type=str, default="outputs/grpo_eval_report.md")
    parser.add_argument("--report_json", type=str, default="outputs/grpo_eval_report.json")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--n_forecast_samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    patch_transformers_cache_api()

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = "cuda"
    print("=" * 70)
    print("Step 1: Build vocabulary")
    print("=" * 70)
    vocabulary, serializer, discretizer = build_vocabulary(args.code_path)
    print(f"TS vocabulary size: {len(vocabulary)}")

    tokenizer = AutoTokenizer.from_pretrained(args.finetune_adapter, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    new_vocab = len(tokenizer.get_vocab())
    print(f"Tokenizer vocab size: {new_vocab}")

    print("\n" + "=" * 70)
    print("Step 2: Load evaluation dataset")
    print("=" * 70)
    from datasets import load_dataset
    extension = os.path.splitext(args.dataset_path)[1].lstrip(".")
    ds = load_dataset(extension, data_files=args.dataset_path, split="train")
    n_total = len(ds)
    print(f"Dataset total: {n_total}")
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(n_total)
    n_fc = min(args.n_forecast_samples, n_total)
    fc_indices = idx[:n_fc].tolist()
    fc_texts = [ds[int(i)]["text"] for i in fc_indices]

    fc_prompts = []
    fc_true_responses = []
    for t in fc_texts:
        prompt, true_resp = build_prompt_from_sample(t)
        fc_prompts.append(prompt)
        fc_true_responses.append(true_resp)
    print(f"Using {n_fc} samples for forecast generation")
    print(f"Example prompt tail: ...{fc_prompts[0][-60:]}")
    print(f"Example true response head: {fc_true_responses[0][:80]}")

    models_to_eval = [
        ("finetune-v2", args.finetune_adapter),
        ("grpo", args.grpo_adapter),
    ]

    all_gen_results = {}
    all_metrics = {}

    for label, adapter_path in models_to_eval:
        print("\n" + "=" * 70)
        print(f"Step 3: Load and evaluate [{label}]")
        print("=" * 70)
        t0 = time.time()
        model = load_model(args.model_path, adapter_path, args.max_seq_length,
                           args.load_in_4bit, new_vocab)
        load_time = time.time() - t0
        print(f"Load time: {load_time:.1f}s")

        is_peft = isinstance(model, PeftModel)
        emb_rows = model.get_input_embeddings().weight.shape[0]
        out_rows = model.get_output_embeddings().weight.shape[0]
        print(f"[{label}] PeftModel={is_peft}, embed_rows={emb_rows}, lm_head_rows={out_rows}")

        print(f"[{label}] Generating forecasts on {n_fc} samples...")
        gen_results = []
        for i in range(n_fc):
            t0 = time.time()
            gen = generate_continuation(model, tokenizer, fc_prompts[i],
                                        max_new_tokens=128, device=device)
            vr = valid_token_rate(gen, serializer)
            rep = repetition_rate(gen, 4)
            dist = distinct_rate(gen, 2)
            fm = forecast_metrics(gen, fc_true_responses[i])
            gen_results.append({
                "generation": gen[:300],
                "valid_token_rate": vr["valid_rate"],
                "valid_tokens": vr["valid"],
                "total_tokens_gen": vr["total"],
                "nan_count": vr["nan_count"],
                "out_of_range": vr["out_of_range"],
                "repeat4gram": rep,
                "distinct2": dist,
                "mae": fm["mae"],
                "mse": fm["mse"],
                "rmse": fm["rmse"],
                "smape": fm["smape"],
                "pred_len": fm["pred_len"],
                "true_len": fm["true_len"],
                "matched": fm["matched"],
                "parsed": fm["parsed"],
                "gen_time": time.time() - t0,
            })
            if (i + 1) % 10 == 0:
                print(f"  [{label}] {i+1}/{n_fc} done")
        all_gen_results[label] = gen_results

        maes = [g["mae"] for g in gen_results if g["mae"] is not None]
        mses = [g["mse"] for g in gen_results if g["mse"] is not None]
        rmses = [g["rmse"] for g in gen_results if g["rmse"] is not None]
        smapes = [g["smape"] for g in gen_results if g["smape"] is not None]
        vrates = [g["valid_token_rate"] for g in gen_results]
        reps = [g["repeat4gram"] for g in gen_results]
        dists = [g["distinct2"] for g in gen_results]
        parsed = [g["parsed"] for g in gen_results]
        pred_lens = [g["pred_len"] for g in gen_results]
        true_len = gen_results[0]["true_len"] if gen_results else 0

        all_metrics[label] = {
            "n_samples": len(gen_results),
            "mean_mae": float(np.mean(maes)) if maes else None,
            "mean_mse": float(np.mean(mses)) if mses else None,
            "mean_rmse": float(np.mean(rmses)) if rmses else None,
            "mean_smape": float(np.mean(smapes)) if smapes else None,
            "mean_valid_token_rate": float(np.mean(vrates)),
            "mean_repeat4gram": float(np.mean(reps)),
            "mean_distinct2": float(np.mean(dists)),
            "parse_rate": sum(parsed) / len(parsed) if parsed else 0,
            "mean_pred_len": float(np.mean(pred_lens)) if pred_lens else 0,
            "true_len": true_len,
        }
        print(f"[{label}] MAE={all_metrics[label]['mean_mae']}, "
              f"ParseRate={all_metrics[label]['parse_rate']}, "
              f"ValidToken={all_metrics[label]['mean_valid_token_rate']:.4f}, "
              f"Repeat4g={all_metrics[label]['mean_repeat4gram']:.4f}, "
              f"Distinct2={all_metrics[label]['mean_distinct2']:.4f}")

        del model
        torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("Step 4: Build report")
    print("=" * 70)

    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump({"metrics": all_metrics, "samples": {
            label: [{"gen": g["generation"][:200], "mae": g["mae"],
                     "valid_rate": g["valid_token_rate"], "rep4": g["repeat4gram"],
                     "dist2": g["distinct2"]} for g in all_gen_results[label][:5]]
            for label in all_gen_results
        }}, f, indent=2, default=str, ensure_ascii=False)

    lines = []
    lines.append("# LFTimeSeries GRPO 模型评估报告\n")
    lines.append(f"- **测试日期**: {time.strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"- **Base model**: `{args.model_path}`")
    lines.append(f"- **Finetune V2 adapter**: `{args.finetune_adapter}`")
    lines.append(f"- **GRPO adapter**: `{args.grpo_adapter}`")
    lines.append(f"- **测试数据集**: `{args.dataset_path}` ({n_fc} 条预测样本)")
    lines.append(f"- **评估脚本**: `training/eval_grpo.py`")
    lines.append("")
    lines.append("## 训练曲线回顾 (GRPO)")
    lines.append("")
    ts_path = os.path.join("outputs", "phi-3.5-mini-grpo-log", "checkpoint-250", "trainer_state.json")
    if os.path.isfile(ts_path):
        ts = json.load(open(ts_path))
        hist = ts.get("log_history", [])
        rewards = [e.get("reward", 0) for e in hist]
        kls = [e.get("kl", 0) for e in hist]
        lines.append(f"- 总步数: {ts.get('global_step')}")
        lines.append(f"- Epoch: {ts.get('epoch')}")
        lines.append(f"- 初始 reward: {rewards[0]:.4f}" if rewards else "N/A")
        lines.append(f"- 最终 reward: {rewards[-1]:.4f}" if rewards else "N/A")
        lines.append(f"- 最大 reward: {max(rewards):.4f}" if rewards else "N/A")
        lines.append(f"- 初始 KL: {kls[0]:.2f}" if kls else "N/A")
        lines.append(f"- 最终 KL: {kls[-1]:.2f}" if kls else "N/A")
        lines.append(f"- 最小 KL: {min(kls):.2f}" if kls else "N/A")
    lines.append("")
    lines.append("## 核心指标对比")
    lines.append("")
    lines.append("| 指标 | Finetune-V2 | GRPO | 变化 |")
    lines.append("|------|-------------|------|------|")
    for m in ["mean_mae", "mean_mse", "mean_rmse", "mean_smape",
              "mean_valid_token_rate", "mean_repeat4gram", "mean_distinct2",
              "parse_rate", "mean_pred_len"]:
        v1 = all_metrics["finetune-v2"].get(m)
        v2 = all_metrics["grpo"].get(m)
        if v1 is not None and v2 is not None:
            if m in ("mean_valid_token_rate", "parse_rate", "mean_distinct2"):
                diff = f"+{(v2-v1)*100:.1f}%" if v2 >= v1 else f"{(v2-v1)*100:.1f}%"
            else:
                diff = f"+{v2-v1:.4f}" if v2 >= v1 else f"{v2-v1:.4f}"
            lines.append(f"| {m} | {v1:.4f} | {v2:.4f} | {diff} |")
        else:
            lines.append(f"| {m} | {v1} | {v2} | N/A |")
    lines.append(f"| true_len | {all_metrics['finetune-v2']['true_len']} | {all_metrics['grpo']['true_len']} | - |")
    lines.append("")
    lines.append("## 生成样本对比 (前5条)")
    lines.append("")
    for i in range(min(5, n_fc)):
        lines.append(f"### Sample {i}")
        lines.append(f"**True response**: `{fc_true_responses[i][:100]}`")
        for label in ["finetune-v2", "grpo"]:
            g = all_gen_results[label][i]
            lines.append(f"**[{label}]** (MAE={g['mae']}, valid={g['valid_token_rate']:.2f}, rep4={g['repeat4gram']:.2f}):")
            lines.append(f"```\n{g['generation'][:200]}\n```")
        lines.append("")

    with open(args.report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Report saved to {args.report_path}")
    print(f"JSON saved to {args.report_json}")


if __name__ == "__main__":
    main()
