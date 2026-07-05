import argparse
import json
import os
import random
import sys
import time
import re
from collections import Counter

import numpy as np
import torch

import unsloth
from unsloth import FastLanguageModel, is_bfloat16_supported
from transformers import AutoTokenizer
from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_vocabulary(code_path, low_limit, high_limit, n_tokens, prec, time_sep, time_flag, nan_flag):
    sys.path.append(code_path)
    from utils.tools import Discretizer, Serializer
    discretizer = Discretizer(low_limit=low_limit, high_limit=high_limit, n_tokens=n_tokens)
    serializer = Serializer(prec=prec, time_sep=time_sep, time_flag=time_flag, nan_flag=nan_flag)
    vocabulary = np.concatenate((discretizer.centers[1:-1], [np.nan])).reshape(-1, 1)
    vocabulary = np.array([serializer.serialize(i) for i in vocabulary])
    return vocabulary, serializer, discretizer


def load_model(model_path, adapter_path, max_seq_length, load_in_4bit, vocab_size, dtype=None):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=dtype,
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


def compute_loss(model, tokenizer, texts, max_seq_length, device, batch_size=4, eos_token="<|endoftext|>"):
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
            enc = tokenizer(
                full,
                truncation=True,
                max_length=max_seq_length,
                padding=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Downcast logits to float32 for stable softmax on bf16/fp16 models
            shift_logits = shift_logits.float()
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


TS_TOKEN_RE = re.compile(r"^###.*###$")


def classify_token(token_id, tokenizer):
    tok_str = tokenizer.convert_ids_to_tokens(token_id)
    if tok_str == tokenizer.eos_token or tok_str == "<|endoftext|>":
        return "eos"
    if isinstance(tok_str, str) and TS_TOKEN_RE.match(tok_str):
        if "Nan" in tok_str:
            return "nan"
        return "numeric"
    return "other"


def group_stats(result):
    groups = {}
    for g, l in zip(result["token_groups"], result["token_losses"]):
        groups.setdefault(g, []).append(l)
    stats = {}
    for g, losses in groups.items():
        stats[g] = {
            "count": len(losses),
            "avg_loss": float(np.mean(losses)),
        }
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
    return {
        "total": total,
        "valid": valid,
        "valid_rate": valid / max(total, 1),
        "nan_count": nan_count,
        "out_of_range": oob,
    }


def repetition_rate(text, n=4):
    tokens = [t for t in text.split(" ") if t.strip() != ""]
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    unique = len(set(ngrams))
    return 1.0 - unique / len(ngrams)


def distinct_rate(text, n=2):
    tokens = [t for t in text.split(" ") if t.strip() != ""]
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def generate_continuation(model, tokenizer, prompt, max_new_tokens=128, device="cuda", temperature=0.0):
    FastLanguageModel.for_inference(model)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1800).to(device)
    with torch.no_grad():
        do_sample = temperature > 0
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_p=0.9 if do_sample else 1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
    return gen


def build_ts_prompt(serializer, values):
    arr = np.array(values, dtype=float)
    return serializer.serialize(arr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code_path", type=str, default=ROOT)
    parser.add_argument("--model_path", type=str, default="phi-3.5-mini")
    parser.add_argument("--adapter_path", type=str, default="outputs/phi-3.5-mini-pretrain-lora")
    parser.add_argument("--dataset_path", type=str, default=os.path.join(ROOT, "dataset", "ChatTime-1-Finetune-100K.csv"))
    parser.add_argument("--report_path", type=str, default="outputs/pretrain_eval_report.json")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--n_eval_samples", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--n_gen_samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--low_limit", type=float, default=-1.0)
    parser.add_argument("--high_limit", type=float, default=1.0)
    parser.add_argument("--n_tokens", type=int, default=10002)
    parser.add_argument("--prec", type=int, default=4)
    parser.add_argument("--time_sep", type=str, default=" ")
    parser.add_argument("--time_flag", type=str, default="###")
    parser.add_argument("--nan_flag", type=str, default="Nan")
    parser.add_argument("--skip_base", action="store_true", default=False)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda"
    report = {"config": vars(args), "sections": {}}

    print("=" * 70)
    print("Step 1: Build vocabulary and prepare tokenizer extension")
    print("=" * 70)
    vocabulary, serializer, discretizer = build_vocabulary(
        args.code_path, args.low_limit, args.high_limit, args.n_tokens,
        args.prec, args.time_sep, args.time_flag, args.nan_flag,
    )
    print(f"Vocabulary size (TS tokens): {len(vocabulary)}")

    base_tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    old_vocab_size = len(base_tok.get_vocab())
    base_tok.add_tokens(vocabulary.tolist())
    new_vocab_size = len(base_tok.get_vocab())
    print(f"Old vocab: {old_vocab_size}, after adding TS tokens: {new_vocab_size}")

    ts_token_set = set(vocabulary.tolist())
    nan_token_str = serializer.serialize(np.array([np.nan]))

    print("\n" + "=" * 70)
    print("Step 2: Load evaluation dataset (random subset)")
    print("=" * 70)
    extension = os.path.splitext(args.dataset_path)[1].lstrip(".")
    ds = load_dataset(extension, data_files=args.dataset_path, split="train")
    n_total = len(ds)
    print(f"Dataset total rows: {n_total}")
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(n_total)
    n_eval = min(args.n_eval_samples, n_total)
    eval_indices = idx[:n_eval].tolist()
    eval_texts = [ds[int(i)]["text"] for i in eval_indices]
    avg_len = np.mean([len(t) for t in eval_texts])
    print(f"Sampled {n_eval} rows for evaluation; avg char len = {avg_len:.0f}")

    EOS_TOKEN = base_tok.eos_token

    results = {}

    # ---------- Load and eval BASE model ----------
    if not args.skip_base:
        print("\n" + "=" * 70)
        print("Step 3: Load BASE model and evaluate")
        print("=" * 70)
        t0 = time.time()
        base_model, base_tok2 = load_model(
            args.model_path, None, args.max_seq_length, args.load_in_4bit, new_vocab_size,
        )
        base_tok2.add_tokens(vocabulary.tolist())
        if base_tok2.pad_token is None:
            base_tok2.pad_token = base_tok2.eos_token
        base_tok2.padding_side = "right"
        emb_rows = base_model.get_input_embeddings().weight.shape[0]
        out_rows = base_model.get_output_embeddings().weight.shape[0]
        print(f"Base model embed rows: {emb_rows}, lm_head rows: {out_rows}")
        print(f"Base load time: {time.time()-t0:.1f}s")

        print("Computing base validation loss...")
        t0 = time.time()
        base_res = compute_loss(base_model, base_tok2, eval_texts, args.max_seq_length, device, args.batch_size, EOS_TOKEN)
        print(f"Base eval_loss={base_res['avg_loss']:.4f} ppl={base_res['perplexity']:.4f} tokens={base_res['total_tokens']} ({time.time()-t0:.1f}s)")
        results["base"] = base_res

        del base_model
        torch.cuda.empty_cache()

    # ---------- Load and eval PRETRAIN model ----------
    print("\n" + "=" * 70)
    print("Step 4: Load PRETRAIN (base + LoRA) model and evaluate")
    print("=" * 70)
    t0 = time.time()
    pt_model, pt_tok = load_model(
        args.model_path, args.adapter_path, args.max_seq_length, args.load_in_4bit, new_vocab_size,
    )
    pt_tok.add_tokens(vocabulary.tolist())
    if pt_tok.pad_token is None:
        pt_tok.pad_token = pt_tok.eos_token
    pt_tok.padding_side = "right"
    emb_rows = pt_model.get_input_embeddings().weight.shape[0]
    out_rows = pt_model.get_output_embeddings().weight.shape[0]
    print(f"Pretrain model embed rows: {emb_rows}, lm_head rows: {out_rows}")

    # integrity checks
    from peft import PeftModel
    is_peft = isinstance(pt_model, PeftModel)
    n_active = sum(1 for p in pt_model.parameters() if p.requires_grad)
    print(f"LoRA loaded (PeftModel): {is_peft}; trainable params: {n_active}")
    print(f"Pretrain load time: {time.time()-t0:.1f}s")

    print("Computing pretrain validation loss...")
    t0 = time.time()
    pt_res = compute_loss(pt_model, pt_tok, eval_texts, args.max_seq_length, device, args.batch_size, EOS_TOKEN)
    print(f"Pretrain eval_loss={pt_res['avg_loss']:.4f} ppl={pt_res['perplexity']:.4f} tokens={pt_res['total_tokens']} ({time.time()-t0:.1f}s)")
    results["pretrain"] = pt_res

    # ---------- Section: Load integrity ----------
    integrity = {
        "tokenizer_vocab_size": new_vocab_size,
        "model_embed_rows": int(emb_rows),
        "model_lm_head_rows": int(out_rows),
        "vocab_matches_embed": (new_vocab_size == emb_rows),
        "lora_loaded": is_peft,
        "trainable_params": n_active,
        "ts_tokens_in_tokenizer": len(ts_token_set),
        "nan_token": nan_token_str,
    }
    # quick forward check
    sample = eval_texts[0][:200]
    enc = pt_tok(sample + EOS_TOKEN, return_tensors="pt").to(device)
    with torch.no_grad():
        out = pt_model(**enc)
    logits = out.logits.float()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = enc["input_ids"][..., 1:].contiguous()
    loss_val = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    ).item()
    integrity["forward_loss_finite"] = bool(np.isfinite(loss_val))
    integrity["forward_loss_value"] = float(loss_val)
    report["sections"]["load_integrity"] = integrity
    print("Integrity:", json.dumps(integrity, indent=2, default=str))

    # ---------- Section: Loss / Perplexity ----------
    loss_section = {
        "base_eval_loss": results.get("base", {}).get("avg_loss"),
        "base_perplexity": results.get("base", {}).get("perplexity"),
        "pretrain_eval_loss": results["pretrain"]["avg_loss"],
        "pretrain_perplexity": results["pretrain"]["perplexity"],
        "n_eval_samples": n_eval,
        "n_eval_tokens": results["pretrain"]["total_tokens"],
    }
    if "base" in results:
        base_l = results["base"]["avg_loss"]
        pt_l = results["pretrain"]["avg_loss"]
        loss_section["relative_improvement"] = float((base_l - pt_l) / base_l * 100)
    report["sections"]["loss_perplexity"] = loss_section
    print("Loss section:", json.dumps(loss_section, indent=2, default=str))

    # ---------- Section: Token group loss ----------
    pt_groups = group_stats(results["pretrain"])
    if "base" in results:
        base_groups = group_stats(results["base"])
    else:
        base_groups = {}
    group_section = {"base": base_groups, "pretrain": pt_groups}
    if base_groups:
        improvements = {}
        for g in pt_groups:
            if g in base_groups and base_groups[g]["count"] > 0:
                improvements[g] = float((base_groups[g]["avg_loss"] - pt_groups[g]["avg_loss"]) / base_groups[g]["avg_loss"] * 100)
        group_section["improvement_pct"] = improvements
    report["sections"]["token_group_loss"] = group_section
    print("Token group section:", json.dumps(group_section, indent=2, default=str))

    # ---------- Section: Generation behavior ----------
    print("\n" + "=" * 70)
    print("Step 5: Fixed-prompt generation test")
    print("=" * 70)
    prompts_spec = [
        ("trend_up", [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]),
        ("trend_down", [0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]),
        ("periodic", [0.10, 0.50, 0.10, 0.50, 0.10, 0.50, 0.10, 0.50]),
        ("near_boundary_low", [-1.00, -0.95, -0.90, -0.85, -0.80]),
        ("near_boundary_high", [0.90, 0.95, 1.00, 0.95, 0.90]),
        ("with_nan", [0.12, np.nan, 0.13, np.nan, 0.14, np.nan, 0.15]),
        ("flat", [0.30, 0.30, 0.30, 0.30, 0.30, 0.30]),
    ]
    # also sample some real prefixes from eval data
    real_prefix_prompts = []
    for i in range(min(args.n_gen_samples, len(eval_texts))):
        txt = eval_texts[i]
        m = re.search(r"(###.*?###(?:\s###.*?###)+)", txt)
        if m:
            seq = m.group(1)
            toks = seq.split(" ")
            if len(toks) >= 20:
                real_prefix_prompts.append(" ".join(toks[:20]))
    gen_section = {"prompts": [], "real_prefix_results": {"base": [], "pretrain": []}}

    def eval_generation(model, tokenizer, prompt, label):
        gen = generate_continuation(model, tokenizer, prompt, max_new_tokens=128, device=device, temperature=0.0)
        vr = valid_token_rate(gen, serializer)
        rep = repetition_rate(gen, 4)
        dist = distinct_rate(gen, 2)
        return {
            "label": label,
            "prompt": prompt[:120] + ("..." if len(prompt) > 120 else ""),
            "generation": gen[:300],
            "valid_token_rate": vr["valid_rate"],
            "valid_tokens": vr["valid"],
            "total_tokens": vr["total"],
            "nan_count": vr["nan_count"],
            "out_of_range": vr["out_of_range"],
            "repeat4gram": rep,
            "distinct2": dist,
        }

    for label, vals in prompts_spec:
        prompt = build_ts_prompt(serializer, vals)
        entry = {"label": label, "prompt": prompt, "base": None, "pretrain": None}
        if not args.skip_base:
            entry["base"] = eval_generation(pt_model, pt_tok, prompt, label) if False else None
        entry["pretrain"] = eval_generation(pt_model, pt_tok, prompt, label)
        gen_section["prompts"].append(entry)
        print(f"[{label}] pretrain valid_rate={entry['pretrain']['valid_token_rate']:.3f} rep4={entry['pretrain']['repeat4gram']:.3f}")

    report["sections"]["generation"] = gen_section

    # ---------- Section: Repetition / diversity aggregate (pretrain) ----------
    rep_aggregate = {
        "mean_repeat4gram": float(np.mean([p["pretrain"]["repeat4gram"] for p in gen_section["prompts"]])),
        "mean_distinct2": float(np.mean([p["pretrain"]["distinct2"] for p in gen_section["prompts"]])),
        "mean_valid_token_rate": float(np.mean([p["pretrain"]["valid_token_rate"] for p in gen_section["prompts"]])),
    }
    report["sections"]["repetition_diversity"] = rep_aggregate
    print("Repetition aggregate:", json.dumps(rep_aggregate, indent=2))

    # ---------- Section: training log alignment ----------
    trainer_state_path = os.path.join(
        os.path.dirname(os.path.dirname(args.adapter_path)),
        "phi-3.5-mini-pretrain-log", "checkpoint-32000", "trainer_state.json",
    )
    if not os.path.isfile(trainer_state_path):
        trainer_state_path = os.path.join("outputs", "phi-3.5-mini-pretrain-log", "checkpoint-32000", "trainer_state.json")
    log_section = {}
    if os.path.isfile(trainer_state_path):
        ts = json.load(open(trainer_state_path))
        hist = ts.get("log_history", [])
        losses = [e["loss"] for e in hist if "loss" in e]
        log_section = {
            "global_step": ts.get("global_step"),
            "epoch": ts.get("epoch"),
            "n_log_entries": len(hist),
            "first_train_loss": losses[0] if losses else None,
            "last_train_loss": losses[-1] if losses else None,
            "min_train_loss": min(losses) if losses else None,
            "offline_eval_loss": results["pretrain"]["avg_loss"],
        }
    report["sections"]["training_log_alignment"] = log_section
    print("Training log section:", json.dumps(log_section, indent=2))

    # ---------- Save report ----------
    os.makedirs(os.path.dirname(args.report_path), exist_ok=True)
    with open(args.report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str, ensure_ascii=False)
    print(f"\nReport saved to {args.report_path}")


if __name__ == "__main__":
    main()
