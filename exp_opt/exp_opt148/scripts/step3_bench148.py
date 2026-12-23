"""exp148 Step 3: heated multi-domain Muse-Glimmer benchmark (K0 vs DFlash M8/M16/DSpark)."""
from __future__ import annotations
import os, sys, json, time, argparse, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt148/scripts')]
import torch, common148 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WORK / 'wmma_build')
from welq.engine.muse_engine import MuseEngine
from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession, filtered_probs

PROMPTS = {
 'Coding': "Write a concise Python function to merge two sorted lists and include two example calls.",
 'Code-Edit': "Refactor this function to handle empty lists safely:\ndef f(x): return x[0] + x[-1]",
 'Tools/JSON': "Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.",
 'Math': "Compute 17 * 23 step by step and explain each arithmetic step concisely.",
 'Chat/Prose': "Explain in two short paragraphs why the sky is blue and why sunsets are red.",
}

@torch.no_grad()
def zero_ctx(eng, df, sess, ids, ctx, sampled, temp, gen):
    from welq.engine.muse_dflash2 import filtered_probs
    if sess is not None: sess.reset_state()
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    if df is not None:
        for lay in df.layers:
            lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
        win = df.window; df.ctx_pos.fill_(-10 ** 9)
        pos = torch.arange(max(0, ctx - win), ctx, dtype=torch.long, device=eng.dev)
        df.ctx_pos.index_copy_(0, torch.remainder(pos, win), pos)
        df.pos = ctx; df.taps_count = ctx
    tok_last = int(ids[-1])
    if df is not None:
        eng.batch_forward([tok_last, tok_last], ctx - 1); eng.commit_mr_batch(ctx - 1, 1)
        logits = eng.mr_logits[0].detach().float()
        if sampled:
            probs = filtered_probs(logits, temp, 0.95, 64)
            pend = int(torch.multinomial(probs, 1, generator=gen).item())
        else:
            pend = int(logits.argmax().item())
        sess.pos = ctx; sess.pending = pend; sess._seq = []
    else:
        eng.reset_state()
        eng.pos.fill_(ctx)
        eng.tok.fill_(tok_last)
        eng.pre_step(tok_last)
    torch.cuda.synchronize()

@torch.no_grad()
def bench_k0(eng, ids, ctx, sampled, temp, n, warm, gen):
    zero_ctx(eng, None, None, ids, ctx, sampled, temp, gen)
    tok = int(eng.get_argmax())
    for _ in range(warm):
        eng.pre_step(tok); eng.graph.replay(); torch.cuda.synchronize()
        tok = int((torch.multinomial(filtered_probs(eng.logits.float(), temp, 0.95, 64), 1, generator=gen).item()) if sampled else eng.get_argmax())
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); emitted = 0; taus = []
    while emitted < n:
        eng.pre_step(tok); eng.graph.replay(); torch.cuda.synchronize()
        tok = int((torch.multinomial(filtered_probs(eng.logits.float(), temp, 0.95, 64), 1, generator=gen).item()) if sampled else eng.get_argmax())
        emitted += 1; taus.append(1)
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    return dict(kind='bench148', mode='k0', ctx=ctx, temp=('T0' if not sampled else 'T1.0'),
                requested=emitted, emitted=emitted, tok_s=round(emitted / wall, 2),
                tok_s_req=round(emitted / wall, 2), tau=1.0, draft_ms=0.0, verify_ms=0.0,
                rounds=emitted, peak_vram_gib=round(peak, 3))

@torch.no_grad()
def bench_df(eng, df, sess, ids, ctx, sampled, temp, n, warm, gen, mode):
    zero_ctx(eng, df, sess, ids, ctx, sampled, temp, gen)
    for _ in range(max(1, warm // 4)):
        em, _ = sess.step(temperature=temp if sampled else 0.0, top_p=0.95, top_k=64 if sampled else 0,
                          generator=gen)
    # reset to a clean probe state after warmup
    zero_ctx(eng, df, sess, ids, ctx, sampled, temp, gen)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); emitted = 0; s0 = len(sess.stats)
    while emitted < n:
        em, rec = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                            top_k=64 if sampled else 0, generator=gen)
        emitted += len(em)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    sts = sess.stats[s0:]; rounds = max(1, len(sts)); peak = torch.cuda.max_memory_allocated() / 2**30
    return dict(kind='bench148', mode=mode, ctx=ctx, temp=('T0' if not sampled else 'T1.0'),
                requested=emitted, emitted=int(emitted), tok_s=round(emitted / wall, 2),
                tok_s_req=round(n / wall, 2), rounds=rounds,
                tau=round(emitted / rounds, 3),
                draft_ms=round(statistics.mean(x['draft_ms'] for x in sts), 3),
                verify_ms=round(1000.0 * wall / rounds - statistics.mean(x['draft_ms'] for x in sts), 3),
                peak_vram_gib=round(peak, 3))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', default='128,2048,8192')
    ap.add_argument('--temps', default='0.0,1.0')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--warm', type=int, default=16)
    ap.add_argument('--modes', default='k0,m8,m16,dspark')
    ap.add_argument('--out', default=str(C.RES / 'step3_bench148.jsonl'))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists(): out.unlink()
    tok = C.load_tok()
    base = tok('The quick brown fox jumps over the lazy dog while noting technical details. ',
               add_special_tokens=False)['input_ids']
    def pad_to(ids, ctx):
        ids = list(ids)
        if len(ids) >= ctx: return ids[-ctx:]
        f = []
        while len(ids) + len(f) < ctx: f.extend(base)
        return ids + f[:ctx - len(ids)]
    raw = {}
    for i, (name, text) in enumerate(PROMPTS.items()):
        txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
        raw[name] = pad_to([int(x) for x in tok(txt, add_special_tokens=False)['input_ids']], 128)
    eng = MuseEngine(str(C.CKPT), max_ctx=8448, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    modes = args.modes.split(',')
    rows = []
    if 'k0' in modes:
        for ctx in [int(x) for x in args.contexts.split(',')]:
            for ts in args.temps.split(','):
                t = float(ts); sampled = t > 0
                for di, (dom, ids) in enumerate(raw.items()):
                    gen = torch.Generator(device=eng.dev).manual_seed(910000 + di * 37) if sampled else None
                    r = bench_k0(eng, pad_to(ids, ctx), ctx, sampled, t if sampled else 0.0, args.n, args.warm, gen)
                    r['domain'] = dom; rows.append(r); C.append(out, r)
                    print('[bench148]', r['mode'], r['ctx'], r['temp'], dom, r['tok_s'], 'peak', r['peak_vram_gib'], flush=True)
    df = None; sessions = {}
    if any(m != 'k0' for m in modes):
        df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
        sessions['m8'] = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=7)
        sessions['m16'] = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=15)
        sessions['dspark'] = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=0.3, max_draft=15)
        for mode in ('m8', 'm16', 'dspark'):
            if mode not in modes: continue
            sess = sessions[mode]
            for ctx in [int(x) for x in args.contexts.split(',')]:
                for ts in args.temps.split(','):
                    t = float(ts); sampled = t > 0
                    for di, (dom, ids) in enumerate(raw.items()):
                        gen = torch.Generator(device=eng.dev).manual_seed(910000 + di * 37) if sampled else None
                        r = bench_df(eng, df, sess, pad_to(ids, ctx), ctx, sampled, t if sampled else 0.0,
                                     args.n, args.warm, gen, mode)
                        r['domain'] = dom; rows.append(r); C.append(out, r)
                        print('[bench148]', r['mode'], r['ctx'], r['temp'], dom, r['tok_s_req'], r['tok_s'], 'tau', r['tau'], 'peak', r['peak_vram_gib'], flush=True)
    # aggregates per mode/ctx/temp/domain and overall
    for mode in modes:
        for ctx in [int(x) for x in args.contexts.split(',')]:
            for temp in ('T0', 'T1.0'):
                sub = [r for r in rows if r['mode'] == mode and r['ctx'] == ctx and r['temp'] == temp]
                if not sub: continue
                for dom in list(PROMPTS) + ['Overall']:
                    ss = sub if dom == 'Overall' else [r for r in sub if r['domain'] == dom]
                    if not ss: continue
                    agg = dict(kind='bench_agg148', mode=mode, ctx=ctx, temp=temp, domain=dom,
                               n=len(ss), tok_s_req=round(statistics.mean(r['tok_s_req'] for r in ss), 2),
                               tok_s=round(statistics.mean(r['tok_s'] for r in ss), 2),
                               tau=round(statistics.mean(r['tau'] for r in ss), 3),
                               draft_ms=round(statistics.mean(r['draft_ms'] for r in ss), 3),
                               verify_ms=round(statistics.mean(r['verify_ms'] for r in ss), 3),
                               peak_vram_gib=round(max(r['peak_vram_gib'] for r in ss), 3))
                    C.append(out, agg)
    print('BENCH148 DONE rows', len(rows), flush=True)
if __name__ == '__main__':
    main()
