#!/usr/bin/env python3
"""Optional decode-speed probe at a fixed context length and KV precision.

Throughput on RDNA4 is content-dependent; record the prompt source, context and KV precision
alongside the number. TTFT is included in the elapsed time, so this is a conservative figure.
"""
import argparse
import json
import os
import sys
import time

_EXLLAMA_DIR = os.environ.get("EXLLAMA_DIR")
if _EXLLAMA_DIR:
    sys.path.insert(0, _EXLLAMA_DIR)

import torch
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("STUDENT_MODEL"), required=True)
    ap.add_argument("--device", type=int, default=int(os.environ.get("DEVICE", 0)))
    ap.add_argument("--context", type=int, default=int(os.environ.get("BENCH_CONTEXT", 2048)))
    ap.add_argument("--prompt-tokens", type=int, default=int(os.environ.get("BENCH_PROMPT_TOKENS", 512)))
    ap.add_argument("--new-tokens", type=int, default=int(os.environ.get("BENCH_NEW_TOKENS", 200)))
    ap.add_argument("--kv-precision", default=os.environ.get("BENCH_KV_PRECISION", "fp16"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config.from_directory(args.model)
    tokenizer = Tokenizer.from_config(config)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.context)
    model.load(device=f"cuda:{args.device}")

    from datasets import load_dataset
    text = "\n\n".join(load_dataset(
        os.environ.get("DATASET", "Salesforce/wikitext"),
        os.environ.get("DATASET_CONFIG", "wikitext-2-raw-v1"),
        split=os.environ.get("DATASET_SPLIT", "test"),
    )["text"])
    ids = tokenizer.encode(text, add_bos=False, encode_special_tokens=False)
    prompt = ids[0, :args.prompt_tokens].unsqueeze(0).contiguous()

    generator = Generator(model=model, cache=cache, tokenizer=tokenizer)
    job = Job(input_ids=prompt, max_new_tokens=args.new_tokens, identifier=0)
    t0 = time.perf_counter()
    generator.enqueue(job)
    while generator.num_remaining_jobs():
        generator.iterate()
    elapsed = time.perf_counter() - t0

    result = {
        "model": args.model,
        "commit": os.environ.get("EXLLAMA_COMMIT"),
        "prompt_source": "wikitext-2-raw-v1/test",
        "prompt_tokens": args.prompt_tokens,
        "new_tokens": args.new_tokens,
        "context": args.context,
        "kv_precision": args.kv_precision,
        "elapsed_s": elapsed,
        "decode_tps": args.new_tokens / elapsed,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

    model.unload()
    config.stc.close()


if __name__ == "__main__":
    main()
