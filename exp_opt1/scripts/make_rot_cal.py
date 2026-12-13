#!/usr/bin/env python3
"""Build a separate calibration window set and cache BF16 teacher logits for Stage 1.

Uses WikiText-2 train (never the Stage 0 eval split) and the same tokenizer/IDs for
teacher and student. Teacher logits are cached once so the 8B model is never loaded
twice at the same time during rotation optimisation.
"""
import argparse
import gc
import json
import os
import random
import time

import torch


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_HF_DIR"), required=True)
    ap.add_argument("--out-dir", default=os.environ.get("ROT_CAL_DIR"), required=True)
    ap.add_argument("--dataset", default=os.environ.get("DATASET", "Salesforce/wikitext"))
    ap.add_argument("--dataset-config", default=os.environ.get("DATASET_CONFIG", "wikitext-2-raw-v1"))
    ap.add_argument("--split", default=os.environ.get("ROT_CAL_SPLIT", "train"))
    ap.add_argument("--rows", type=int, default=int(os.environ.get("ROT_CAL_ROWS", 16)))
    ap.add_argument("--length", type=int, default=int(os.environ.get("ROT_CAL_LENGTH", 256)))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("ROT_CAL_SEED", 0)))
    ap.add_argument("--dtype", default=os.environ.get("ROT_DTYPE", "bfloat16"))
    return ap.parse_args()


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text = "\n\n".join(load_dataset(args.dataset, args.dataset_config, split=args.split)["text"])
    ids = tokenizer.encode(text, add_special_tokens=False)
    usable = len(ids) - args.length
    if usable <= 0:
        raise SystemExit("not enough calibration tokens")
    rng = random.Random(args.seed)
    starts = [rng.randrange(0, usable) for _ in range(args.rows)]
    windows = [ids[s:s + args.length] for s in starts]

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", low_cpu_mem_usage=True)
    model.eval()
    vocab = model.config.vocab_size

    meta = {"model": args.model, "dataset": args.dataset, "dataset_config": args.dataset_config,
            "split": args.split, "seed": args.seed, "rows": args.rows, "length": args.length,
            "vocab_size": vocab, "starts": starts}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    for i, w in enumerate(windows):
        path = os.path.join(args.out_dir, f"teacher_{i:05d}.pt")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"-- cal window {i + 1}/{len(windows)}: cached", flush=True)
            continue
        t0 = time.perf_counter()
        input_ids = torch.tensor([w], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=input_ids, use_cache=False).logits
        logits = logits[0, :-1, :vocab].to(torch.float16).cpu()
        torch.save({"input_ids": torch.tensor([w]), "logits": logits}, path)
        print(f"-- cal window {i + 1}/{len(windows)} in {time.perf_counter() - t0:.1f}s", flush=True)
        del logits, input_ids
        gc.collect()

    print(f"-- Calibration cached in {args.out_dir}")


if __name__ == "__main__":
    main()
