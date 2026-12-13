#!/usr/bin/env python3
"""Paired WikiText-2 KLD + PPL, BF16 teacher vs EXL3 student.

Two phases so the 16 GB card never holds both models:

  --phase teacher : tokenise once with the EXL3 tokenizer, run the HF BF16 model on those
                    exact IDs, cache fp16 logits per window under --out-dir.
  --phase student : run the EXL3 model on the same IDs, score against the cached logits.

Token IDs are the source of truth. The HF logits are cropped to tokenizer.actual_vocab_size,
so both distributions are over exactly the same vocabulary.
"""
import argparse
import gc
import json
import math
import os
import sys
import time

_EXLLAMA_DIR = os.environ.get("EXLLAMA_DIR")
if _EXLLAMA_DIR:
    sys.path.insert(0, _EXLLAMA_DIR)

import torch
from exllamav3 import Config, Model, Tokenizer
from exllamav3.util.measures import compute_kl_div, compute_target_log_probs

_FALLBACK_WARNED = False


def _warn_fallback():
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        print("-- Triton measure kernels unavailable; using fp32 torch fallback", file=sys.stderr)
        _FALLBACK_WARNED = True


def kl_div(student, teacher, vocab_size):
    try:
        return compute_kl_div(student, teacher, vocab_size)
    except Exception:
        _warn_fallback()
        lp_s = torch.log_softmax(student[..., :vocab_size].float(), dim=-1)
        lp_t = torch.log_softmax(teacher[..., :vocab_size].float(), dim=-1)
        return (lp_t.exp() * (lp_t - lp_s)).sum(dim=-1)


def target_log_probs(logits, targets, vocab_size):
    try:
        return compute_target_log_probs(logits, targets, vocab_size)
    except Exception:
        _warn_fallback()
        lp = torch.log_softmax(logits[..., :vocab_size].float(), dim=-1)
        return lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).flatten()


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("teacher", "student"), required=True)
    ap.add_argument("--config-dir", default=os.environ.get("STUDENT_MODEL"),
                    help="EXL3 model dir, used only for its tokenizer/config")
    ap.add_argument("--teacher-model", default=os.environ.get("MODEL_HF_DIR"),
                    help="HF BF16 checkpoint (teacher phase)")
    ap.add_argument("--student-model", default=os.environ.get("STUDENT_MODEL"),
                    help="EXL3 model dir (student phase)")
    ap.add_argument("--out-dir", required=True, help="where teacher logits are cached")
    ap.add_argument("--out", default=None, help="student phase: result JSON path")
    ap.add_argument("--dataset", default=os.environ.get("DATASET", "Salesforce/wikitext"))
    ap.add_argument("--dataset-config", default=os.environ.get("DATASET_CONFIG", "wikitext-2-raw-v1"))
    ap.add_argument("--split", default=os.environ.get("DATASET_SPLIT", "test"))
    ap.add_argument("--length", type=int, default=int(os.environ.get("EVAL_LENGTH", 1024)))
    ap.add_argument("--rows", type=int, default=int(os.environ.get("EVAL_ROWS", 20)))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("EVAL_SEED", 0)))
    ap.add_argument("--device", type=int, default=int(os.environ.get("DEVICE", 0)))
    ap.add_argument("--kl-chunk", type=int, default=int(os.environ.get("KL_CHUNK", 128)))
    ap.add_argument("--window-mode", choices=("contiguous", "random"), default="contiguous")
    ap.add_argument("--window-offset", type=int, default=0,
                    help="first window start; seed N uses N * EVAL_LENGTH")
    return ap.parse_args()


def tokenize(args, tokenizer):
    from datasets import load_dataset
    text = "\n\n".join(load_dataset(args.dataset, args.dataset_config, split=args.split)["text"])
    ids = tokenizer.encode(text, add_bos=False, encode_special_tokens=False)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    return ids[0].tolist()


def make_windows(ids, length, rows, seed, mode, offset=0):
    usable = len(ids) - length
    if usable <= 0:
        raise RuntimeError(f"not enough tokens ({len(ids)}) for length {length}")
    starts = list(range(offset, usable - 1, length))[:rows]
    if mode == "random":
        import random
        rng = random.Random(seed + offset)
        starts = [rng.randrange(0, usable) for _ in range(rows)]
    if len(starts) < rows:
        raise RuntimeError(f"only {len(starts)} windows, need {rows}")
    return [ids[s:s + length] for s in starts], starts


def run_teacher(args):
    if not args.config_dir:
        raise SystemExit("--config-dir (an EXL3 model dir) is required for the tokenizer")
    if not args.teacher_model:
        raise SystemExit("--teacher-model is required in teacher phase")

    config = Config.from_directory(args.config_dir)
    tokenizer = Tokenizer.from_config(config)
    vocab_size = tokenizer.actual_vocab_size
    ids = tokenize(args, tokenizer)
    windows, starts = make_windows(ids, args.length, args.rows, args.seed, args.window_mode,
                                   args.window_offset)
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM
    print(f"-- Loading BF16 teacher {args.teacher_model} (vocab crop {vocab_size})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()

    meta = {"vocab_size": vocab_size, "starts": starts, "length": args.length,
            "rows": args.rows, "seed": args.seed, "dataset": args.dataset,
            "dataset_config": args.dataset_config, "split": args.split,
            "window_mode": args.window_mode, "window_offset": args.window_offset,
            "token_ids": windows}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)

    for i, window in enumerate(windows):
        window_path = os.path.join(args.out_dir, f"teacher_{i:05d}.pt")
        if os.path.exists(window_path) and os.path.getsize(window_path) > 0:
            print(f"-- teacher window {i + 1}/{len(windows)}: cached, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        input_ids = torch.tensor([window], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=input_ids, use_cache=False).logits
        # position j predicts token j+1; the last position has no target in this window
        logits = logits[0, :-1, :vocab_size].to(torch.float16).cpu()
        torch.save({"input_ids": torch.tensor(window), "logits": logits}, window_path)
        print(f"-- teacher window {i + 1}/{len(windows)} in {time.perf_counter() - t0:.1f}s",
              flush=True)
        del logits, input_ids
        gc.collect()

    print(f"-- Teacher logits cached in {args.out_dir}")


def run_student(args):
    if not args.student_model:
        raise SystemExit("--student-model is required in student phase")

    config = Config.from_directory(args.student_model)
    tokenizer = Tokenizer.from_config(config)
    vocab_size = tokenizer.actual_vocab_size
    meta = json.load(open(os.path.join(args.out_dir, "meta.json")))
    if meta["vocab_size"] != vocab_size:
        raise SystemExit(f"vocab mismatch: cached {meta['vocab_size']}, student {vocab_size}")

    print(f"-- Loading EXL3 student {args.student_model}", flush=True)
    model = Model.from_config(config)
    model.load(device=f"cuda:{args.device}")
    dev = model.output_device

    window_results = {}
    for i in range(meta["rows"]):
        window_path = os.path.join(args.out_dir, f"student_{i:05d}.json")
        if os.path.exists(window_path):
            window_results[i] = json.load(open(window_path))
            print(f"-- student window {i + 1}/{meta['rows']}: cached, skipping", flush=True)
            continue
        cached = torch.load(os.path.join(args.out_dir, f"teacher_{i:05d}.pt"),
                            map_location="cpu", weights_only=True)
        input_ids = cached["input_ids"]
        t_logits = cached["logits"]
        sid = input_ids.unsqueeze(0).to(dev)
        with torch.inference_mode():
            s_logits = model.forward(sid, {"attn_mode": "flash_attn_nc"})[0, :-1, :vocab_size]
        assert s_logits.shape == t_logits.shape, (s_logits.shape, t_logits.shape)

        w_kl = w_nt = w_nll_t = w_nll_s = 0.0
        for a in range(0, s_logits.shape[0], args.kl_chunk):
            b = min(a + args.kl_chunk, s_logits.shape[0])
            s_chunk = s_logits[a:b]
            t_chunk = t_logits[a:b].to(dev).float()
            targets = input_ids[a + 1:b + 1].to(dev)
            kl = kl_div(s_chunk, t_chunk, vocab_size)
            nll_t = -target_log_probs(t_chunk, targets, vocab_size)
            nll_s = -target_log_probs(s_chunk, targets, vocab_size)
            w_kl += kl.sum().item()
            w_nll_t += nll_t.sum().item()
            w_nll_s += nll_s.sum().item()
            w_nt += b - a

        window_results[i] = {
            "window": i, "tokens": w_nt,
            "kld_sum": w_kl, "nll_t_sum": w_nll_t, "nll_s_sum": w_nll_s,
            "kld": w_kl / w_nt,
            "teacher_ppl": math.exp(w_nll_t / w_nt),
            "student_ppl": math.exp(w_nll_s / w_nt),
        }
        with open(os.path.join(args.out_dir, f"student_{i:05d}.json"), "w") as f:
            json.dump(window_results[i], f)
        print(f"-- student window {i + 1}/{meta['rows']}: "
              f"kld {w_kl / w_nt:.5f} nats/token", flush=True)
        del s_logits, t_logits, sid
        gc.collect()

    missing = [i for i in range(meta["rows"]) if i not in window_results]
    if missing:
        raise SystemExit(f"missing cached student windows: {missing}")
    per_window = [window_results[i] for i in range(meta["rows"])]
    n_tokens = sum(w["tokens"] for w in per_window)
    kl_sum = sum(w["kld_sum"] for w in per_window)
    nll_teacher_sum = sum(w["nll_t_sum"] for w in per_window)
    nll_student_sum = sum(w["nll_s_sum"] for w in per_window)
    klds = [w["kld"] for w in per_window]
    mean_kld = kl_sum / n_tokens
    stderr = (sum((k - mean_kld) ** 2 for k in klds) / (len(klds) - 1)) ** 0.5 / len(klds) ** 0.5 \
        if len(klds) > 1 else None
    result = {
        "student_model": args.student_model,
        "teacher_logits_dir": args.out_dir,
        "vocab_size": vocab_size,
        "n_tokens": int(n_tokens),
        "wt2_kld_nats": mean_kld,
        "wt2_kld_stderr": stderr,
        "wt2_teacher_ppl": math.exp(nll_teacher_sum / n_tokens),
        "wt2_student_ppl": math.exp(nll_student_sum / n_tokens),
        "per_window": per_window,
        "protocol": {k: meta[k] for k in ("dataset", "dataset_config", "split", "length",
                                          "rows", "seed", "window_mode", "window_offset")},
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "per_window"}, indent=2))

    model.unload()
    config.stc.close()


if __name__ == "__main__":
    args = get_args()
    if args.phase == "teacher":
        run_teacher(args)
    else:
        run_student(args)
