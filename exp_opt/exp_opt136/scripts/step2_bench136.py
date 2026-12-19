"""exp136 Step 2: heated pure-BF16 prefill speed/VRAM + long-context NIAH.
- v127/v128 ctx2048/8192 bf16 KV heated prefill: >=2300/>=2400 tok/s; v127 8K peak<=14.5GiB
- v127/v128 ctx32768 int4 KV prefill peak <=15.0GiB
- v127 ctx131072 int4 KV NIAH (depth 0.5) exact + peak <=15.0GiB"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt136/scripts')]
import torch
from common136 import RES, V127, V128, PROMPT, FILLER, make_ctx, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_bench136.jsonl'
CKPTS = {'v127': V127, 'v128': V128}
PASSKEY = '482917'


def heated_prefill(eng, ids, cs=512, trials=3):
    # assumes engine already warmed on a short prompt; reset before each pass
    ts = []; peaks = []
    for _ in range(trials):
        eng.reset_state(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        eng.prefill_chunked(ids, chunk_size=cs)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
        peaks.append(torch.cuda.max_memory_reserved() / 2**30)
    wall = min(ts)
    return wall, max(peaks)


def build_niah_ids(tok, ctx, depth=0.5, passkey=PASSKEY):
    unit_ids = [int(x) for x in tok.encode(FILLER, add_special_tokens=False)]
    reps = (ctx + 64 + len(unit_ids) - 1) // len(unit_ids)
    filler_ids = (unit_ids * reps)[:ctx + 64]
    pk_ids = [int(x) for x in tok.encode(
        f" The secret passkey is {passkey}. Remember this number. ", add_special_tokens=False)]
    q_ids = [int(x) for x in tok.encode(
        "\nQuestion: What is the secret passkey? Answer: The secret passkey is",
        add_special_tokens=False)]
    d = max(1, int(ctx * float(depth)))
    remain = ctx - d - len(pk_ids) - len(q_ids)
    assert remain > 0
    ids = filler_ids[:d] + pk_ids + filler_ids[d:d + remain] + q_ids
    assert len(ids) == ctx
    return ids


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctxs', default='2048,8192')
    ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--skip-long', action='store_true')
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    # heated short/medium prefill on bf16 KV
    for name in args.ckpts.split(','):
        torch.cuda.empty_cache(); gc.collect()
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        warm_ids = make_ctx(tok, PROMPT, 128)
        eng.reset_state(); eng.prefill_chunked(warm_ids, chunk_size=512); torch.cuda.synchronize()
        for ctx in [int(x) for x in args.ctxs.split(',')]:
            ids = make_ctx(tok, PROMPT, ctx)
            wall, peak = heated_prefill(eng, ids, 512, 3)
            tok_s = ctx / wall
            target = 2300.0 if ctx == 2048 else 2400.0
            peak_limit = 14.5
            rec = dict(kind='bench136', phase='heated_bf16', ckpt=name, ctx=ctx,
                       kv_dtype='bf16', chunk_size=512, trials=3,
                       wall_ms=round(wall * 1000.0, 3), tok_s=round(tok_s, 2),
                       target_tok_s=target, peak_reserved_gib=round(peak, 4),
                       peak_limit_gib=peak_limit,
                       pass_speed=bool(tok_s >= target),
                       pass_vram=bool(peak <= peak_limit),
                       pass_all=bool(tok_s >= target and peak <= peak_limit))
            append(OUT, rec)
            print(f'[bench136] {name} ctx{ctx} bf16 {tok_s:.1f} tok/s peak {peak:.3f} GiB', flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()

    if not args.skip_long:
        # 32K int4 KV both checkpoints
        for name in ('v127', 'v128'):
            torch.cuda.empty_cache(); gc.collect()
            ctx = 32768
            eng = Qwen4Engine(str(CKPTS[name]), max_ctx=ctx, kv_dtype='int4', verbose=False, model_dir=str(md))
            eng.reset_state(); eng.prefill_chunked(make_ctx(tok, PROMPT, 128), chunk_size=512); torch.cuda.synchronize()
            ids = make_ctx(tok, PROMPT, ctx)
            seg = 1024
            eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            t0 = time.perf_counter()
            for pos in range(0, len(ids), seg):
                eng.prefill_chunked(ids[pos:pos + seg], chunk_size=512, resume=(pos > 0))
                if pos + seg < len(ids):
                    torch.cuda.empty_cache()
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            peak = torch.cuda.max_memory_reserved() / 2**30
            rec = dict(kind='bench136', phase='long_32k_int4', ckpt=name, ctx=ctx,
                       kv_dtype='int4', chunk_size=512, seg=seg, trials=1,
                       wall_ms=round(wall * 1000.0, 3), tok_s=round(ctx / wall, 2),
                       peak_reserved_gib=round(peak, 4), peak_limit_gib=15.0,
                       pass_vram=bool(peak <= 15.0),
                       pass_all=bool(peak <= 15.0))
            append(OUT, rec)
            print(f'[bench136] {name} ctx{ctx} int4 {rec["tok_s"]:.1f} tok/s peak {peak:.3f} GiB', flush=True)
            del eng; gc.collect(); torch.cuda.empty_cache()

        # v127 128K int4 NIAH
        torch.cuda.empty_cache(); gc.collect()
        ctx = 131072
        seg = 1024
        eng = Qwen4Engine(str(V127), max_ctx=ctx + 512, kv_dtype='int4', verbose=False, model_dir=str(md))
        ids = build_niah_ids(tok, ctx, depth=0.5)
        eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for pos in range(0, len(ids), seg):
            eng.prefill_chunked(ids[pos:pos + seg], chunk_size=512, resume=(pos > 0))
            if pos + seg < len(ids):
                torch.cuda.empty_cache()
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        peak_pre = torch.cuda.max_memory_reserved() / 2**30
        out_toks = []
        cur = int(eng.get_argmax())
        for _ in range(24):
            out_toks.append(cur)
            eng.run_token(cur, use_graph=False, sync=True)
            cur = int(eng.get_argmax())
        text = tok.decode(out_toks, skip_special_tokens=True)
        peak = torch.cuda.max_memory_reserved() / 2**30
        exact = bool(PASSKEY in text)
        rec = dict(kind='bench136', phase='niah_128k_int4', ckpt='v127', ctx=ctx,
                   kv_dtype='int4', chunk_size=512, seg=seg, depth=0.5, prompt_tokens=len(ids),
                   wall_ms=round(prefill_s * 1000.0, 3),
                   tok_s=round(len(ids) / max(prefill_s, 1e-9), 2),
                   niah_exact=exact, passkey=PASSKEY, answer=text[:240],
                   generated_tokens=len(out_toks),
                   peak_reserved_prefill_gib=round(peak_pre, 4),
                   peak_reserved_gib=round(peak, 4), peak_limit_gib=15.0,
                   pass_niah=bool(exact), pass_vram=bool(peak_pre <= 15.0 and peak <= 15.0),
                   pass_all=bool(exact and peak_pre <= 15.0 and peak <= 15.0))
        append(OUT, rec)
        print(f'[bench136] v127 ctx131072 int4 NIAH={exact} prefill {prefill_s:.1f}s '
              f'peak {peak_pre:.3f}/{peak:.3f} GiB', flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()

    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    print('BENCH136 DONE', len(rows), 'all_pass', all(r['pass_all'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
