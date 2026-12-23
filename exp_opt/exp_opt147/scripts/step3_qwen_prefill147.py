"""exp147 Step 3: Qwen4 v127 large-chunk + head-alias prefill speed and 8K/32K parity."""
from __future__ import annotations
import os, sys, json, time, argparse, subprocess, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
import common147 as C
import torch


def make_ids(tok, ctx):
    text = ("Write a Python function that returns the longest increasing subsequence of an integer list, "
            "then write the equivalent Rust implementation using binary search. Include comments and example calls. ")
    filler = ("The quick brown fox jumps over the lazy dog while noting historical facts and "
              "technical details in a steady prose style. ")
    p = [int(x) for x in tok.encode(text, add_special_tokens=False)]
    f = [int(x) for x in tok.encode(filler, add_special_tokens=False)]
    need = max(0, ctx - len(p)); ff = []
    while len(ff) < need: ff.extend(f)
    return (ff[:need] + p)[:ctx]


@torch.no_grad()
def run_after_one(ctx, seg_max=8192):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    tok = C.load_tok(); md = resolve_model_dir(None)
    eng = Qwen4Engine(str(C.V127), max_ctx=ctx + 64, kv_dtype=('bf16' if ctx <= 32768 else 'int4'),
                      verbose=False, model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=True, kv_vram_fraction=1.0)
    try:
        ids = make_ids(tok, ctx)
        seg = min(int(seg_max), ctx)
        # heated warmup (allocator + kernels/rocBLAS plan), as in exp137 protocol
        warm = ids[:128]
        eng.prefill_chunked(warm, chunk_size=256)
        torch.cuda.synchronize(); eng.reset_state(); torch.cuda.synchronize()
        trials_n = 3 if ctx <= 32768 else 1
        walls = []; peaks_a = []; peaks_r = []
        for _t in range(trials_n):
            eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter(); pos = 0
            while pos < len(ids):
                end = min(len(ids), pos + seg)
                eng.prefill_chunked(ids[pos:end], chunk_size=8192, resume=(pos > 0))
                pos = end
            torch.cuda.synchronize(); walls.append(time.perf_counter() - t0)
            peaks_a.append(torch.cuda.max_memory_allocated() / 2**30)
            peaks_r.append(torch.cuda.max_memory_reserved() / 2**30)
        wall = min(walls)
        rec = dict(kind='qwen_prefill147', variant='after', ctx=ctx, seg=seg, chunk_size=8192,
                   head_alias=True, trials=trials_n, walls_s=[round(w,4) for w in walls],
                   wall_s=round(wall, 4), tok_s=round(ctx / max(wall, 1e-9), 2),
                   peak_alloc_gib=round(max(peaks_a), 4),
                   peak_reserved_gib=round(max(peaks_r), 4))
        C.append(C.RES / 'step3_qwen_prefill147.jsonl', rec)
        print('[qwen_prefill147]', rec, flush=True)
    finally:
        del eng; gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def run_after(ctxs, seg_max=8192):
    env = os.environ.copy(); env.update({k: str(v) for k, v in C.run_env().items() if k != 'PATH'})
    for ctx in ctxs:
        segm = 8192 if ctx <= 32768 else 2048
        logp = C.WORK / f'after_{ctx}.log'
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--after-ctx', str(ctx),
               '--seg-max', str(segm)]
        with open(logp, 'w') as lf:
            r = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            print(logp.read_text()[-3000:], flush=True); raise SystemExit(f'after ctx {ctx} failed')


@torch.no_grad()
def run_child(ctx, variant, out_logits):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    tok = C.load_tok(); md = resolve_model_dir(None)
    before = (variant == 'before')
    eng = Qwen4Engine(str(C.V127), max_ctx=ctx + 128, kv_dtype=('bf16' if ctx <= 32768 else 'int4'),
                      verbose=False, model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=True, kv_vram_fraction=1.0)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    ids = make_ids(tok, ctx)
    seg = min(8192, ctx); cs = 256 if before else 8192
    pos = 0
    while pos < len(ids):
        end = min(len(ids), pos + seg)
        eng.prefill_chunked(ids[pos:end], chunk_size=cs, resume=(pos > 0))
        pos = end
    torch.cuda.synchronize()
    lg0 = eng.logits.detach().float().cpu().clone(); cur = int(lg0.argmax())
    toks = [cur]; logits = [lg0]
    for _ in range(31):
        eng.pre_step(cur); torch.cuda.synchronize(); eng.graph.replay(); torch.cuda.synchronize()
        lg = eng.logits.detach().float().cpu().clone(); cur = int(lg.argmax())
        toks.append(cur); logits.append(lg)
    torch.save({'toks': toks, 'logits': torch.stack(logits)}, out_logits)
    print('[qwen_parity child]', variant, ctx, 'toks', toks[:4], flush=True)


@torch.no_grad()
def run_parity(ctxs):
    from welq.engine.qwen4_engine import resolve_model_dir
    md = resolve_model_dir(None); tok = C.load_tok()
    ldir = C.WORK / 'qwen_parity147'; ldir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env.update({k: str(v) for k, v in C.run_env().items() if k != 'PATH'})
    for ctx in ctxs:
        res = {}
        for variant in ('before', 'after'):
            lf = ldir / f'{ctx}_{variant}.pt'
            logp = C.WORK / f'parity_{ctx}_{variant}.log'
            cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--child-ctx', str(ctx),
                   '--child-variant', variant, '--child-out', str(lf)]
            with open(logp, 'w') as lf_log:
                r = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf_log, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                print(logp.read_text()[-3000:], flush=True); raise SystemExit(1)
            res[variant] = torch.load(str(lf), map_location='cpu', weights_only=False)
        a, b = res['before'], res['after']
        l0 = a['logits'].reshape(-1).float(); l1 = b['logits'].reshape(-1).float()
        cos = float(torch.nn.functional.cosine_similarity(l0, l1, dim=0))
        dmax = float((a['logits'] - b['logits']).abs().max())
        gm = sum(int(x == y) for x, y in zip(a['toks'], b['toks']))
        rec = dict(kind='qwen_prefill_parity147', ctx=ctx, gen_tokens=32,
                   before_toks=a['toks'], after_toks=b['toks'], token_match=gm,
                   logits_cos=cos, logits_max_abs=dmax,
                   status='PASS' if (gm == 32 and cos >= 0.99995) else 'FAIL')
        C.append(C.RES / 'step3_qwen_prefill147.jsonl', rec)
        print('[qwen_parity147]', {k: rec[k] for k in ('ctx','token_match','logits_cos','logits_max_abs','status')}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctxs', default='2048,8192,32768,131072,262144')
    ap.add_argument('--after', action='store_true')
    ap.add_argument('--after-ctx', type=int, default=0)
    ap.add_argument('--parity', action='store_true')
    ap.add_argument('--parity-ctxs', default='8192,32768')
    ap.add_argument('--seg-max', type=int, default=8192)
    ap.add_argument('--child-ctx', type=int, default=0)
    ap.add_argument('--child-variant', default='after')
    ap.add_argument('--child-out', default='')
    args = ap.parse_args()
    if args.child_ctx:
        run_child(args.child_ctx, args.child_variant, args.child_out); return
    if args.after_ctx:
        run_after_one(args.after_ctx, seg_max=args.seg_max); return
    if args.after:
        run_after([int(x) for x in args.ctxs.split(',')], seg_max=args.seg_max)
    if args.parity:
        run_parity([int(x) for x in args.parity_ctxs.split(',')])

if __name__ == '__main__':
    main()
