"""exp136 Step 1: strict prefill-vs-sequential-decode parity on v127 & v128, T=128 and
T=2048, chunk=256 and locked chunk=512; also chunk256/chunk512 equivalence and 32/32
exact greedy next-token match. Uses fp32 KV (default engine parity reference)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt136/scripts')]
import torch
import torch.nn.functional as F
from common136 import RES, V127, V128, PROMPT, make_ctx, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step1_parity136.jsonl'
CKPTS = {'v127': V127, 'v128': V128}


def metrics(a, b):
    a = a.float(); b = b.float()
    rel = ((a - b).norm() / b.norm()).item()
    cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return round(rel, 8), round(cos, 8), int(a.argmax()), int(b.argmax())


@torch.no_grad()
def gen32(eng, n=32):
    out = [int(eng.get_argmax())]
    for _ in range(n - 1):
        eng.run_token(out[-1], use_graph=True, sync=True)
        out.append(int(eng.get_argmax()))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--ctxs', default='128,2048')
    args = ap.parse_args()
    if OUT.exists(): OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    summaries = []
    for name in args.ckpts.split(','):
        torch.cuda.empty_cache(); gc.collect()
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='fp32', verbose=False,
                          model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print('[parity136] loaded', name, flush=True)
        for ctx in [int(x) for x in args.ctxs.split(',')]:
            ids = make_ctx(tok, PROMPT, ctx)
            # sequential decode reference + 32 next greedy tokens
            eng.reset_state()
            t0 = time.time()
            for tid in ids:
                eng.run_token(tid, use_graph=True, sync=True)
            dec_log = eng.logits.clone(); torch.cuda.synchronize()
            dec_toks = gen32(eng, 32)
            dec_s = time.time() - t0
            print(f'[parity136] {name} T{ctx} decode {dec_s:.1f}s argmax={int(dec_log.argmax())}', flush=True)
            pre_logs = {}; pre_toks = {}; records = []
            for chunk in (256, 512):
                eng.reset_state(); torch.cuda.synchronize()
                t1 = time.perf_counter()
                eng.prefill_chunked(ids, chunk_size=chunk)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t1
                lg = eng.logits.clone()
                toks = gen32(eng, 32)
                pre_logs[chunk] = lg; pre_toks[chunk] = toks
                rel, cos, am_pre, am_dec = metrics(lg, dec_log)
                gm = sum(int(a == b) for a, b in zip(toks, dec_toks))
                rec = dict(kind='parity136', ckpt=name, ctx=ctx, chunk_size=chunk,
                           kv_dtype='fp32', prompt_tokens=ctx,
                           cos_sim=cos, rel_L2=rel, argmax_prefill=am_pre,
                           argmax_decode=am_dec, argmax_match=bool(am_pre == am_dec),
                           greedy_match=gm, greedy_total=32,
                           greedy_exact=bool(gm == 32),
                           prefill_wall_ms=round(wall * 1000.0, 3),
                           prefill_tok_s=round(ctx / wall, 2),
                           pass_parity=bool(cos >= 0.9999 and rel <= 0.005),
                           pass_all=bool(cos >= 0.9999 and rel <= 0.005 and gm == 32))
                records.append(rec); append(OUT, rec)
            rel_eq, cos_eq, am1, am2 = metrics(pre_logs[512], pre_logs[256])
            eqg = sum(int(a == b) for a, b in zip(pre_toks[512], pre_toks[256]))
            eq = dict(kind='chunk_equiv136', ckpt=name, ctx=ctx, chunk_a=256, chunk_b=512,
                      rel_L2=rel_eq, cos_sim=cos_eq, max_abs=float((pre_logs[512] - pre_logs[256]).abs().max()),
                      greedy_match=eqg, greedy_total=32,
                      bit_equal=bool(torch.equal(pre_logs[512], pre_logs[256])),
                      pass_all=bool(rel_eq <= 1e-5 and cos_eq >= 0.999999 and eqg == 32))
            append(OUT, eq); records.append(eq)
            summaries.append(dict(kind='parity_summary136', ckpt=name, ctx=ctx,
                                  pass_all=bool(all(r['pass_all'] for r in records))))
        del eng; gc.collect(); torch.cuda.empty_cache()
    ok = all(r['pass_all'] for r in summaries)
    append(OUT, dict(kind='parity_global_summary136', pass_all=bool(ok), n_cases=len(summaries)))
    print('PARITY136 DONE all_pass', ok, flush=True)
    if not ok: raise SystemExit(1)


if __name__ == '__main__':
    main()
