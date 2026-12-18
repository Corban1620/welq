"""exp123 Step0: Mia EXL3 16GB (v2/v3) real live B=1 decode tok/s at ctx 128 and 2048.

Uses the existing q4_35b patched ExLlamaV3 runtime (tabby-venv).  Runs a short heated
128-token greedy decode per context and records heated tok/s, ms/tok, peak VRAM.
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
from pathlib import Path
MIA = '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB'
EX_REPO = '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3'
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt123' / 'results'
sys.path.insert(0, EX_REPO)
import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job, ArgmaxSampler


def clean_exit(code):
    torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    time.sleep(0.5); sys.stdout.flush(); os._exit(code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=MIA)
    ap.add_argument('--max-new', type=int, default=128)
    ap.add_argument('--out', default=str(RES / 'step0_mia_live123.jsonl'))
    ap.add_argument('--label', default='mia_v2_16gb')
    args = ap.parse_args()
    t0 = time.time()
    cfg0 = Config.from_directory(args.model)
    tok = Tokenizer.from_config(cfg0)
    para = ("The quick brown fox jumps over the lazy dog while a precise engineering benchmark "
            "records every token latency across the long formatted prompt stream. ")
    base_text = (para * 300)
    ids_all = tok.encode(base_text, encode_special_tokens=False).flatten()
    assert len(ids_all) >= 2048, len(ids_all)
    recs = []
    for ctx in (128, 2048):
        tl = time.time()
        cfg = Config.from_directory(args.model)
        model = Model.from_config(cfg)
        cache_tokens = max(2048, ((ctx + args.max_new + 255) // 256) * 256)
        cache = Cache(model, max_num_tokens=cache_tokens, max_batch_size=1)
        model.load(progressbar=False)
        load_s = time.time() - tl
        gen = Generator(model=model, cache=cache, tokenizer=tok)
        prompt_ids = ids_all[:ctx].clone().view(1, -1).contiguous()
        def run(max_new):
            job = Job(input_ids=prompt_ids, max_new_tokens=max_new, sampler=ArgmaxSampler())
            gen.enqueue(job)
            n = 0; t_first = None; t_start = time.time()
            while gen.num_remaining_jobs():
                for r in gen.iterate():
                    if r.get('stage') == 'streaming':
                        if r.get('token_ids') is not None:
                            n += int(r['token_ids'].numel())
                        if t_first is None and n > 0:
                            t_first = time.time()
            t_end = time.time()
            return n, t_start, t_first, t_end
        # warmup (autotune + graph capture)
        run(16)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        n, ts, tf, te = run(args.max_new)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        decoded = max(1, n - 1)
        dec_s = max(1e-9, te - tf)
        toks = decoded / dec_s
        rec = dict(kind='mia_live_decode123', model=args.label, model_path=str(args.model), engine='q4_35b exllamav3',
                   ctx=ctx, cache_tokens=cache_tokens, generated_tokens=n, max_new_tokens=args.max_new,
                   heated_tok_s=round(toks, 3), ms_per_tok=round(1000.0 / toks, 4),
                   ttft_s=round(tf - ts, 4), decode_wall_s=round(te - ts, 4),
                   peak_vram_gib=round(float(peak), 3), model_load_s=round(load_s, 2),
                   prompt_tokens=int(prompt_ids.numel()))
        recs.append(rec)
        print(json.dumps(rec, sort_keys=True), flush=True)
        del gen, cache, model; gc.collect(); torch.cuda.empty_cache()
    with open(args.out, 'a') as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    clean_exit(0)


if __name__ == '__main__':
    main()
