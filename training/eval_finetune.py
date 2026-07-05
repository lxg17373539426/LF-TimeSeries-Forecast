import argparse
import builtins
import json
import os
import sys
import time
import re
from collections import Counter

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import unsloth
from unsloth import FastLanguageModel, is_bfloat16_supported
from transformers import AutoTokenizer
from datasets import load_dataset

try:
    import safetensors
    if not hasattr(builtins, "safe_open"):
        builtins.safe_open = safetensors.safe_open
except Exception:
    pass


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_vocabulary(code_path, low_limit=-1, high_limit=1, n_tokens=10002, prec=4, time_sep=" ", time_flag="###", nan_flag="Nan"):
    sys.path.append(code_path)
    from utils.tools import Discretizer, Serializer
    discretizer = Discretizer(low_limit=low_limit, high_limit=high_limit, n_tokens=n_tokens)
    serializer = Serializer(prec=prec, time_sep=time_sep, time_flag=time_flag, nan_flag=nan_flag)
    vocabulary = np.concatenate((discretizer.centers[1:-1], [np.nan])).reshape(-1, 1)
    vocabulary = np.array([serializer.serialize(i) for i in vocabulary])
    return vocabulary, serializer, discretizer


def load_model(model_path, adapter_path, max_seq_length, load_in_4bit, vocab_size):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
        resize_model_vocab=vocab_size,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    FastLanguageModel.for_inference(model)
    if adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        FastLanguageModel.for_inference(model)
    return model, tokenizer


TS_TOKEN_RE = re.compile(r"^###.*###$")


def classify_token(token_id, tokenizer):
    tok_str = tokenizer.convert_ids_to_tokens(token_id)
    if tok_str == tokenizer.eos_token or tok_str == "":
        return "eos"
    if isinstance(tok_str, str) and TS_TOKEN_RE.match(tok_str):
        if "Nan" in tok_str:
            return "nan"
        return "numeric"
    return "other"


def compute_loss(model, tokenizer, texts, max_seq_length, device, batch_size=4, eos_token=""):
    model.eval()
    all_token_losses = []
    all_token_ids = []
    all_token_groups = []
    total_loss_sum = 0.0
    total_tokens = 0
    n_batches = (len(texts) + batch_size - 1) // batch_size
    with torch.no_grad():
        for b in range(n_batches):
            batch_texts = texts[b * batch_size:(b + 1) * batch_size]
            full = [t + eos_token for t in batch_texts]
            enc = tokenizer(full, truncation=True, max_length=max_seq_length, padding=True, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
            flat_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(shift_labels.size())
            for i in range(shift_labels.size(0)):
                for j in range(shift_labels.size(1)):
                    lab = shift_labels[i, j].item()
                    if lab == -100:
                        continue
                    all_token_losses.append(flat_loss[i, j].item())
                    all_token_ids.append(lab)
                    all_token_groups.append(classify_token(lab, tokenizer))
            mask = (shift_labels != -100)
            total_loss_sum += (flat_loss * mask).sum().item()
            total_tokens += mask.sum().item()
    avg_loss = total_loss_sum / max(total_tokens, 1)
    perplexity = float(np.exp(min(avg_loss, 20.0)))
    return {
        "avg_loss": avg_loss,
        "perplexity": perplexity,
        "total_tokens": total_tokens,
        "token_losses": all_token_losses,
        "token_ids": all_token_ids,
        "token_groups": all_token_groups,
    }


def compute_response_only_loss(model, tokenizer, texts, max_seq_length, device, batch_size=4, eos_token=""):
    """Compute loss only on tokens after '### Response:' up to EOS."""
    model.eval()
    response_marker = "### Response:"
    marker_len = len(response_marker)
    total_loss_sum = 0.0
    total_tokens = 0
    n_batches = (len(texts) + batch_size - 1) // batch_size
    with torch.no_grad():
        for b in range(n_batches):
            batch_texts = texts[b * batch_size:(b + 1) * batch_size]
            full = [t + eos_token for t in batch_texts]
            enc = tokenizer(full, truncation=True, max_length=max_seq_length, padding=True, return_tensors="pt", return_offsets_mapping=True)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            offset_mapping = enc["offset_mapping"]
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            # mask out everything up to and including '### Response:'
            for i in range(len(full)):
                text = full[i]
                char_pos = text.find(response_marker)
                if char_pos < 0:
                    labels[i, :] = -100
                    continue
                marker_end = char_pos + marker_len
                offs = offset_mapping[i]
                resp_start = None
                for j in range(len(offs)):
                    if offs[j][0].item() >= marker_end:
                        resp_start = j
                        break
                if resp_start is None:
                    labels[i, :] = -100
                else:
                    labels[i, :resp_start] = -100
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
            flat_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(shift_labels.size())
            mask = (shift_labels != -100)
            total_loss_sum += (flat_loss * mask).sum().item()
            total_tokens += mask.sum().item()
    avg_loss = total_loss_sum / max(total_tokens, 1)
    ppl = float(np.exp(min(avg_loss, 20.0)))
    return {"avg_loss": avg_loss, "perplexity": ppl, "total_tokens": total_tokens}


def group_stats(result):
    groups = {}
    for g, l in zip(result["token_groups"], result["token_losses"]):
        groups.setdefault(g, []).append(l)
    stats = {}
    for g, losses in groups.items():
        stats[g] = {"count": len(losses), "avg_loss": float(np.mean(losses))}
    return stats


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
    return {"total": total, "valid": valid, "valid_rate": valid / max(total, 1), "nan_count": nan_count, "out_of_range": oob}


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


def extract_input_response(text):
    """Extract Input sequence and Response sequence from a finetune sample."""
    m_input = re.search(r"### Input:\n(.*?)(?:### Response:|$)", text, re.DOTALL)
    m_response = re.search(r"### Response:\n(.*)", text, re.DOTALL)
    input_seq = m_input.group(1).strip() if m_input else ""
    response_seq = m_response.group(1).strip() if m_response else ""
    return input_seq, response_seq


def build_prompt_from_sample(text):
    """Build a prompt that ends at '### Response:' (no response content)."""
    idx = text.find("### Response:")
    if idx < 0:
        return text, ""
    prompt = text[:idx + len("### Response:")]
    response = text[idx + len("### Response:"):].strip()
    return prompt, response


def generate_continuation(model, tokenizer, prompt, max_new_tokens=128, device="cuda"):
    FastLanguageModel.for_inference(model)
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


def forecast_metrics(pred_text, true_text, serializer):
    """Parse predicted and true sequences, compute MAE/MSE/RMSE/sMAPE."""
    try:
        pred_vals = serializer.inverse_serialize(pred_text)
    except Exception:
        pred_vals = np.array([])
    try:
        true_vals = serializer.inverse_serialize(true_text)
    except Exception:
        true_vals = np.array([])
    metrics = {
        "pred_len": len(pred_vals),
        "true_len": len(true_vals),
        "parsed": len(pred_vals) > 0,
    }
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code_path", type=str, default=ROOT)
    parser.add_argument("--model_path", type=str, default="phi-3.5-mini")
    parser.add_argument("--pretrain_adapter", type=str, default="outputs/phi-3.5-mini-pretrain-lora")
    parser.add_argument("--finetune_adapter", type=str, default="outputs/phi-3.5-mini-finetune-lora")
    parser.add_argument("--dataset_path", type=str, default=os.path.join(ROOT, "dataset", "ChatTime-1-Finetune-100K.csv"))
    parser.add_argument("--report_json", type=str, default="outputs/finetune_eval_report.json")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--n_eval_samples", type=int, default=256)
    parser.add_argument("--n_forecast_samples", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda"
    report = {"config": vars(args), "sections": {}}

    print("=" * 70)
    print("Step 1: Build vocabulary")
    print("=" * 70)
    vocabulary, serializer, discretizer = build_vocabulary(args.code_path)
    print(f"TS vocabulary size: {len(vocabulary)}")

    base_tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    old_vocab = len(base_tok.get_vocab())
    base_tok.add_tokens(vocabulary.tolist())
    new_vocab = len(base_tok.get_vocab())
    print(f"Old vocab: {old_vocab}, new vocab: {new_vocab}")
    EOS_TOKEN = base_tok.eos_token

    print("\n" + "=" * 70)
    print("Step 2: Load evaluation dataset")
    print("=" * 70)
    extension = os.path.splitext(args.dataset_path)[1].lstrip(".")
    ds = load_dataset(extension, data_files=args.dataset_path, split="train")
    n_total = len(ds)
    print(f"Dataset total: {n_total}")
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(n_total)
    n_eval = min(args.n_eval_samples, n_total)
    eval_indices = idx[:n_eval].tolist()
    eval_texts = [ds[int(i)]["text"] for i in eval_indices]
    print(f"Sampled {n_eval} rows for loss eval")

    n_fc = min(args.n_forecast_samples, n_eval)
    fc_texts = eval_texts[:n_fc]
    print(f"Using {n_fc} of those for forecast generation")

    # Build prompts for forecast: prompt (up to ### Response:) + true response
    fc_prompts = []
    fc_true_responses = []
    fc_input_seqs = []
    for t in fc_texts:
        prompt, true_resp = build_prompt_from_sample(t)
        inp, resp = extract_input_response(t)
        fc_prompts.append(prompt)
        fc_true_responses.append(true_resp)
        fc_input_seqs.append(inp)
    print(f"Built {len(fc_prompts)} forecast prompts")
    print(f"Example prompt tail: ...{fc_prompts[0][-60:]}")
    print(f"Example true response head: {fc_true_responses[0][:80]}")

    models_to_eval = [
        ("base", None),
        ("pretrain", args.pretrain_adapter),
        ("finetune", args.finetune_adapter),
    ]

    all_results = {}
    all_gen_results = {}

    for label, adapter_path in models_to_eval:
        print("\n" + "=" * 70)
        print(f"Step 3: Load and evaluate [{label}]")
        print("=" * 70)
        t0 = time.time()
        model, tokenizer = load_model(args.model_path, adapter_path, args.max_seq_length, args.load_in_4bit, new_vocab)
        tokenizer.add_tokens(vocabulary.tolist())
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        load_time = time.time() - t0
        print(f"Load time: {load_time:.1f}s")

        # integrity
        from peft import PeftModel
        is_peft = isinstance(model, PeftModel)
        emb_rows = model.get_input_embeddings().weight.shape[0]
        out_rows = model.get_output_embeddings().weight.shape[0]
        print(f"[{label}] PeftModel={is_peft}, embed_rows={emb_rows}, lm_head_rows={out_rows}")

        # full-text loss
        print(f"[{label}] Computing full-text loss on {n_eval} samples...")
        t0 = time.time()
        res = compute_loss(model, tokenizer, eval_texts, args.max_seq_length, device, args.batch_size, EOS_TOKEN)
        print(f"[{label}] full loss={res['avg_loss']:.4f} ppl={res['perplexity']:.4f} tokens={res['total_tokens']} ({time.time()-t0:.1f}s)")

        # response-only loss
        print(f"[{label}] Computing response-only loss...")
        t0 = time.time()
        resp_res = compute_response_only_loss(model, tokenizer, eval_texts, args.max_seq_length, device, args.batch_size, EOS_TOKEN)
        print(f"[{label}] response-only loss={resp_res['avg_loss']:.4f} ppl={resp_res['perplexity']:.4f} tokens={resp_res['total_tokens']} ({time.time()-t0:.1f}s)")

        # token group stats
        gstats = group_stats(res)
        print(f"[{label}] token groups: {json.dumps(gstats, default=str)}")

        all_results[label] = {
            "full_loss": res["avg_loss"],
            "full_perplexity": res["perplexity"],
            "full_total_tokens": res["total_tokens"],
            "response_loss": resp_res["avg_loss"],
            "response_perplexity": resp_res["perplexity"],
            "response_total_tokens": resp_res["total_tokens"],
            "token_groups": gstats,
            "load_time": load_time,
            "is_peft": is_peft,
            "embed_rows": int(emb_rows),
            "lm_head_rows": int(out_rows),
        }

        # forecast generation
        if label == "finetune" or label == "pretrain" or label == "base":
            print(f"[{label}] Generating forecasts on {n_fc} samples...")
            gen_results = []
            for i in range(n_fc):
                t0 = time.time()
                gen = generate_continuation(model, tokenizer, fc_prompts[i], max_new_tokens=128, device=device)
                vr = valid_token_rate(gen, serializer)
                rep = repetition_rate(gen, 4)
                dist = distinct_rate(gen, 2)
                fm = forecast_metrics(gen, fc_true_responses[i], serializer)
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

        del model
        torch.cuda.empty_cache()

    # ---------- Build report sections ----------
    report["sections"]["integrity"] = {label: {k: v for k, v in all_results[label].items() if k in ("is_peft", "embed_rows", "lm_head_rows", "load_time")} for label in all_results}

    report["sections"]["loss_comparison"] = {label: {
        "full_loss": all_results[label]["full_loss"],
        "full_perplexity": all_results[label]["full_perplexity"],
        "response_loss": all_results[label]["response_loss"],
        "response_perplexity": all_results[label]["response_perplexity"],
        "response_total_tokens": all_results[label]["response_total_tokens"],
    } for label in all_results}

    report["sections"]["token_group_loss"] = {label: all_results[label]["token_groups"] for label in all_results}

    # forecast aggregate
    forecast_agg = {}
    for label, gens in all_gen_results.items():
        maes = [g["mae"] for g in gens if g["mae"] is not None]
        mses = [g["mse"] for g in gens if g["mse"] is not None]
        rmses = [g["rmse"] for g in gens if g["rmse"] is not None]
        smapes = [g["smape"] for g in gens if g["smape"] is not None]
        vrates = [g["valid_token_rate"] for g in gens]
        reps = [g["repeat4gram"] for g in gens]
        dists = [g["distinct2"] for g in gens]
        parsed = [g["parsed"] for g in gens]
        pred_lens = [g["pred_len"] for g in gens]
        true_len = gens[0]["true_len"] if gens else 0
        forecast_agg[label] = {
            "n_samples": len(gens),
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
    report["sections"]["forecast_accuracy"] = forecast_agg

    # sample forecasts from finetune
    report["sections"]["forecast_samples"] = {
        "finetune": [{"prompt_tail": fc_prompts[i][-60:], "true_response_head": fc_true_responses[i][:100], "generation": all_gen_results["finetune"][i]["generation"][:200], "mae": all_gen_results["finetune"][i]["mae"]} for i in range(min(5, n_fc))]
    }

    # training log alignment
    ts_path = os.path.join("outputs", "phi-3.5-mini-finetune-log", "checkpoint-3200", "trainer_state.json")
    if os.path.isfile(ts_path):
        ts = json.load(open(ts_path))
        hist = ts.get("log_history", [])
        losses = [e["loss"] for e in hist if "loss" in e]
        report["sections"]["training_log"] = {
            "global_step": ts.get("global_step"),
            "epoch": ts.get("epoch"),
            "first_train_loss": losses[0] if losses else None,
            "last_train_loss": losses[-1] if losses else None,
            "min_train_loss": min(losses) if losses else None,
            "offline_full_eval_loss": all_results["finetune"]["full_loss"],
            "offline_response_eval_loss": all_results["finetune"]["response_loss"],
        }

    os.makedirs(os.path.dirname(args.report_json), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str, ensure_ascii=False)
    print(f"\nReport saved to {args.report_json}")


if __name__ == "__main__":
    main()
