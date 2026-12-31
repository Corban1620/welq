"""exp165 Step 1: fast zero-KV probe benchmark (T=0/T=1.0) for mode/guard tuning."""
from __future__ import annotations
import os, sys, json, time, argparse, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import torch
import common165 as C

PROMPTS = {
 'Coding': "Write a concise Python function to merge two sorted lists and include two example calls.",
 'Code-Edit': "Refactor this function to handle empty lists safely:\ndef f(x): return x[0] + x[-1]",
 'Tools/JSON': "Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.",
 'Math': "Compute 17 * 23 step by step and explain each arithmetic step concisely.",
 'Chat/Prose': "Explain in two short paragraphs why the sky is blue and why sunsets are red.",
}


def zero_ctx(eng, df, sess, ids, ctx, sampled, temp, gen, lookup):
    if sess is not None:
        sess.reset_state()
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    if df is not None:
        for lay in df.layers:
            lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
        win = df.window
        df.ctx_pos.fill_(-10 ** 9)
        pos = torch.arange(max(0, ctx - win), ctx, dtype=torch.long, device=eng.dev)
        df.ctx_pos.index_copy_(0, torch.remainder(pos, win), pos)
        df.pos = ctx; df.taps_count = ctx
    tok_last = int(ids[-1])
    logits = None
    if df is not None or sess is not None:
        eng.batch_forward([tok_last, tok_last], ctx - 1); eng.commit_mr_batch(ctx - 1, 1)
        logits = eng.mr_logits[0].detach().float()
        if sampled:
            from welq.engine.muse_dflash2 import filtered_probs
            probs = filtered_probs(logits, temp, 0.95, 64)
            pend = int(torch.multinomial(probs, 1, generator=gen).item())
        else:
            pend = int(logits.argmax().item())
        if sess is not None:
            sess.pos = ctx; sess.pending = pend; sess._seq = []
            if lookup and sess.lookup is not None:
                sess.lookup.reset(ids)
        return pend
    eng.reset_state(); eng.pos.fill_(ctx); eng.tok.fill_(tok_last); eng.pre_step(tok_last)
    return None


@torch.no_grad()
def bench_k0(eng, ids, ctx, sampled, temp, n, warm, gen):
    # target-only K0 using engine single-token graph
    eng.reset_state()
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    tok_last = int(ids[-1])
    eng.pos.fill_(ctx); eng.tok.fill_(tok_last); eng.pre_step(tok_last)
    if sampled:
        from welq.engine.muse_dflash2 import filtered_probs
        probs = filtered_probs(eng.logits, temp, 0.95, 64)
        tok = int(torch.multinomial(probs, 1, generator=gen).item())
    else:
        tok = eng.get_argmax()
    for _ in range(warm):
        eng.pos.fill_(ctx); eng.pre_step(tok); eng.graph.replay(); torch.cuda.synchronize()
        if sampled:
            probs = filtered_probs(eng.logits, temp, 0.95, 64)
            tok = int(torch.multinomial(probs, 1, generator=gen).item())
        else:
            tok = eng.get_argmax()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); emitted = 0
    while emitted < n:
        eng.pos.fill_(ctx + emitted)
        eng.pre_step(tok); eng.graph.replay(); torch.cuda.synchronize()
        if sampled:
            probs = filtered_probs(eng.logits, temp, 0.95, 64)
            tok = int(torch.multinomial(probs, 1, generator=gen).item())
        else:
            tok = eng.get_argmax()
        emitted += 1
    wall = time.perf_counter() - t0
    return dict(kind='bench_probe165', mode='k0', ctx=ctx, temp=('T0' if not sampled else 'T1.0'),
                requested=emitted, emitted=emitted, tok_s=round(emitted / wall, 2),
                tok_s_req=round(emitted / wall, 2), tau=1.0, draft_ms=0.0, verify_ms=0.0,
                rounds=emitted, peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                guard_fallbacks=0, lookup_rounds=0)


@torch.no_grad()
def bench_sess(eng, df, sess, ids, ctx, sampled, temp, n, warm, gen, mode, lookup):
    zero_ctx(eng, df if sess.dflash is not None else None, sess, ids, ctx, sampled, temp, gen, lookup)
    sess.ensure_m1_calibrated(ctx, sess.pending)
    for _ in range(max(1, warm // 4)):
        sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                  top_k=64 if sampled else 0, generator=gen)
    zero_ctx(eng, df if sess.dflash is not None else None, sess, ids, ctx, sampled, temp, gen, lookup)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); emitted = 0; s0 = len(sess.stats)
    while emitted < n:
        em, rec = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                            top_k=64 if sampled else 0, generator=gen)
        emitted += len(em)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    sts = sess.stats[s0:]; rounds = max(1, len(sts))
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    return dict(kind='bench_probe165', mode=mode, ctx=ctx, temp=('T0' if not sampled else 'T1.0'),
                requested=emitted, emitted=int(emitted), tok_s=round(emitted / wall, 2),
                tok_s_req=round(n / wall, 2), rounds=rounds,
                tau=round(emitted / rounds, 3),
                draft_ms=round(statistics.mean(x['draft_ms'] for x in sts), 3),
                verify_ms=round(max(0.0, 1000.0 * wall / rounds - statistics.mean(x['draft_ms'] for x in sts)), 3),
                peak_vram_gib=round(peak, 3),
                guard_fallbacks=sum(1 for x in sts if x['suffix_source'] == 'target_m1'),
                lookup_rounds=sum(1 for x in sts if x['suffix_source'] in ('lookup', 'agree')),
                staged_rounds=sum(1 for x in sts if x.get('staged_m16')))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', default='128')
    ap.add_argument('--temps', default='1.0,0.0')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--warm', type=int, default=8)
    ap.add_argument('--modes', default='k0,m16,dspark,lookup,auto')
    ap.add_argument('--domains', default='all')
    ap.add_argument('--max-draft-auto', type=int, default=15)
    ap.add_argument('--dspark-thresh', type=float, default=0.3)
    ap.add_argument('--out', default=str(C.RES / 'step1_bench_probe165.jsonl'))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists(): out.unlink()
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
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
    for name, text in PROMPTS.items():
        txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
        raw[name] = pad_to([int(x) for x in tok(txt, add_special_tokens=False)['input_ids']], 128)
    eng = MuseEngine(str(C.CKPT), max_ctx=8448, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    modes = args.modes.split(',')
    doms = list(PROMPTS) if args.domains == 'all' else args.domains.split(',')
    rows = []
    for mode in modes:
        sess = None; lookup = False; usedf = None
        if mode == 'k0':
            pass
        elif mode == 'lookup':
            lookup = True; usedf = None
            sess = MuseDFlashSession(eng, None, spec_mode='lookup', max_draft=7, lookup=True)
        elif mode in ('m8', 'm16', 'dspark'):
            lookup = False; usedf = df
            md = 7 if mode == 'm8' else args.max_draft_auto
            dt = args.dspark_thresh if mode == 'dspark' else None
            sess = MuseDFlashSession(eng, df, spec_mode='dflash', dspark_thresh=dt, max_draft=md,
                                     lookup=False)
        elif mode == 'auto':
            lookup = True; usedf = df
            auto_thr = os.environ.get('WELQ_MUSE_AUTO_DSPARK', '')
            auto_thr = float(auto_thr) if auto_thr not in ('', 'none', 'None') else None
            sess = MuseDFlashSession(eng, df, spec_mode='auto', dspark_thresh=auto_thr,
                                     max_draft=args.max_draft_auto, lookup=True)
        else:
            raise ValueError(mode)
        for ctx in [int(x) for x in args.contexts.split(',')]:
            for tstr in args.temps.split(','):
                temp = float(tstr); sampled = temp > 0
                for di, dom in enumerate(doms):
                    ids = pad_to(raw[dom], ctx)
                    gen = torch.Generator(device=eng.dev).manual_seed(910000 + di * 37) if sampled else None
                    if mode == 'k0':
                        r = bench_k0(eng, ids, ctx, sampled, temp, args.n, args.warm, gen)
                    else:
                        r = bench_sess(eng, usedf, sess, ids, ctx, sampled, temp, args.n, args.warm, gen, mode, lookup)
                    r['domain'] = dom
                    rows.append(r); C.append(out, r)
                    print('[bench165]', mode, ctx, r['temp'], dom, r['tok_s_req'], 'tau', r['tau'],
                          'fallback', r['guard_fallbacks'], flush=True)
        del sess
    for mode in modes:
        for ctx in [int(x) for x in args.contexts.split(',')]:
            for temp in ('T0', 'T1.0'):
                sub = [r for r in rows if r['mode'] == mode and r['ctx'] == ctx and r['temp'] == temp]
                if not sub: continue
                for dom in list(PROMPTS) + ['Overall']:
                    ss = sub if dom == 'Overall' else [r for r in sub if r['domain'] == dom]
                    if not ss: continue
                    agg = dict(kind='bench_probe_agg165', mode=mode, ctx=ctx, temp=temp, domain=dom,
                               n=len(ss), tok_s_req=round(statistics.mean(r['tok_s_req'] for r in ss), 2),
                               tok_s=round(statistics.mean(r['tok_s'] for r in ss), 2),
                               tau=round(statistics.mean(r['tau'] for r in ss), 3),
                               draft_ms=round(statistics.mean(r['draft_ms'] for r in ss), 3),
                               verify_ms=round(statistics.mean(r['verify_ms'] for r in ss), 3),
                               peak_vram_gib=round(max(r['peak_vram_gib'] for r in ss), 3))
                    C.append(out, agg)
    print('BENCH_PROBE165 DONE', flush=True)


if __name__ == '__main__':
    main()
