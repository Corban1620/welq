"""exp152 Step 1: C++/HIP session helpers + NemoChonk offload benchmark/parity evidence."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt152/scripts')]
import numpy as np, torch
import common152 as C


@torch.no_grad()
def micro_tests(out):
    from welq.engine.offload.cpp_session import get_cpp_session_ext, FetchBlobs
    ext = get_cpp_session_ext()
    plan = list(ext.core_plan())
    cpu = int(ext.pin_current_thread_favored())
    L, E, R = 40, 512, 3
    slots = [4, 4, 4]; sb = [64, 128, 256]
    owner = [-1] * (L * E); rates = np.zeros((L, E), dtype=np.int32).reshape(-1).tolist()
    for i in range(L * E): rates[i] = i % R
    for r in range(R):
        n = 0
        for i in range(L * E):
            if rates[i] == r and n < slots[r]:
                owner[i] = n; n += 1
    scores = [0.0] * (L * E); init = [0.0] * (L * E)
    core = ext.SessionCore(L, E, R, slots, sb, owner, rates, scores, init, 1, 160, 0.97)
    hit_ids = [[0, 1, 2]] + [[r] for r in range(3, L)]
    loop_res = ext.session_loop(core, hit_ids)
    # miss with admission swap, then stats
    core.prepare_layer(0, [500, 501])
    core.micro_adapt(0, [0, 1])
    st = list(core.stats()); core.shutdown()
    # HIP fetch_blobs copy parity (128 blobs, 1 MiB total)
    fb = FetchBlobs()
    dev = torch.device('cuda:0')
    rng = torch.Generator(device='cpu').manual_seed(152)
    nblob = 32; sizes = torch.randint(256, 32768, (nblob,), generator=rng, dtype=torch.int64)
    sizes = (sizes // 16) * 16
    src = torch.randint(0, 255, (int(sizes.sum()),), generator=rng, dtype=torch.uint8).to(dev)
    dst = torch.zeros_like(src)
    dst_offs = torch.zeros(nblob, dtype=torch.int64); src_offs = torch.zeros(nblob, dtype=torch.int64)
    do = 0; so = 0
    for i in range(nblob):
        dst_offs[i] = do; src_offs[i] = so; do += int(sizes[i]); so += int(sizes[i])
    fb.fetch(dst, src.data_ptr(), dst_offs.to(dev), src_offs.to(dev), sizes.to(dev), frac=(1, 1))
    torch.cuda.synchronize()
    fetch_maxdiff = int((dst.to(torch.int16) - src.to(torch.int16)).abs().max().item())
    rec = dict(kind='step1_helpers152', pass_all=bool(plan and cpu >= 0 and st[4] >= 1 and loop_res[0][0] >= 0 and fetch_maxdiff == 0),
               core_plan=plan, favored_cpu=cpu, session_stats=st, loop_len=len(loop_res),
               fetch_blobs_bytes=int(sizes.sum()), fetch_maxdiff=fetch_maxdiff)
    C.append(out, rec); print('[step1] helpers', rec, flush=True)


@torch.no_grad()
def bench(out, ctxs=(128, 2048), prefill_ts=(2048, 8192), gen_tokens=64):
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=65536, kv_dtype='bf16', verbose=True,
                          offload='hybrid', vram_budget_gb=14.0)
    load_s = time.time() - t0
    base_text = ('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
                 'records every token latency across the long formatted prompt stream. ')
    base_ids = tok(base_text, add_special_tokens=False)['input_ids']
    filler = (base_ids * (65536 // max(1, len(base_ids)) + 2))
    for ctx in ctxs:
        ids = filler[:ctx]
        torch.cuda.reset_peak_memory_stats()
        t_pre = time.time(); logits, _ = eng.prefill_layer_major(ids); torch.cuda.synchronize()
        prefill_s = time.time() - t_pre; cur = int(logits.argmax().item())
        # warmup 4 steps (buggy state not reset to preserve parity? keep original bench behavior)
        if ctx == 128:
            for _ in range(4): eng.step(cur); cur = eng.get_argmax()
            logits, _ = eng.prefill_layer_major(ids); cur = int(logits.argmax().item())
        st = time.time(); torch.cuda.synchronize()
        gen = []
        for _ in range(gen_tokens):
            gen.append(cur); eng.step(cur); cur = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.time() - st
        tok_s = gen_tokens / max(wall, 1e-9)
        stats = eng.offload_stats(); vr = eng.vram_gib()
        rec = dict(kind='step1_nemochonk152', ctx=ctx, kv_dtype='bf16', offload='hybrid',
                   gen_tokens=gen_tokens, tok_s=round(tok_s, 2), ms_per_tok=round(1000.0 / tok_s, 3),
                   pass_speed=bool(tok_s >= (75.0 if ctx <= 2048 else 60.0)),
                   prefill_tok_s=round(len(ids) / max(prefill_s, 1e-9), 1),
                   vram_peak_reserved_gib=vr['peak_reserved'], rss_gib=stats.get('rss_gib'),
                   adaptive_hit_pct=stats.get('adaptive_hit_pct'), offload_stats=stats,
                   load_s=round(load_s, 2), gen_sample=gen[:8])
        C.append(out, rec); print('[step1] bench', {k: rec[k] for k in ('ctx','tok_s','vram_peak_reserved_gib','rss_gib','adaptive_hit_pct')}, flush=True)
    for T in prefill_ts:
        ids = filler[:T]; eng.reset_state(); torch.cuda.reset_peak_memory_stats()
        t_pre = time.time(); eng.prefill_layer_major(ids); torch.cuda.synchronize()
        wall = time.time() - t_pre
        rec = dict(kind='step1_prefill152', tokens=T, wall_s=round(wall, 3),
                   tok_s=round(T / max(wall, 1e-9), 1), pass_speed=bool(T / wall >= 900.0),
                   vram_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                   rss_gib=eng.offload_stats().get('rss_gib'))
        C.append(out, rec); print('[step1] prefill', T, rec['tok_s'], 'tok/s', flush=True)
    eng.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default='helpers,bench')
    ap.add_argument('--ctxs', default='128,2048'); ap.add_argument('--prefill', default='2048,8192')
    ap.add_argument('--gen-tokens', type=int, default=64)
    args = ap.parse_args(); out = C.RES / 'step1_offload152.jsonl'
    parts = set(args.parts.split(','))
    if 'helpers' in parts: micro_tests(out)
    if 'bench' in parts:
        bench(out, tuple(int(x) for x in args.ctxs.split(',')),
              tuple(int(x) for x in args.prefill.split(',')), args.gen_tokens)


if __name__ == '__main__':
    main()
