"""exp149 Step 4: live 16 GB RX 9070 XT benchmarks for both new tiers.

  * K=0 graph/eager decode @ ctx 128/2048/8192 (bf16 KV), graph-vs-eager parity
  * large-chunk + head-alias prefill @ 2K/8K (>=2000 tok/s target)
  * MTP hybrid / DFlash-2 fixed M8 / DFlash-2 DSpark effective tok/s over 8 prompts
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt137/scripts')]
import torch
import common149 as C
from welq.engine.qwen4_engine import Qwen4Engine
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.qwen4_dflash2 import Qwen4DFlash2
from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession

TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400
MTP_PATH = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
DF_DIR = ROOT / 'exp_opt/exp_opt137/work/dflash2'
DSPARK_THRESH = 0.3


def cmp_logits(a, b):
    a = a.detach().float().reshape(-1).cpu(); b = b.detach().float().reshape(-1).cpu()
    return (float((a - b).abs().max()), float((a - b).norm() / (b.norm() + 1e-30)),
            float((a @ b) / (a.norm() * b.norm() + 1e-30)))


@torch.no_grad()
def graph_loop(eng, n=128):
    st = torch.cuda.Event(True); en = torch.cuda.Event(True)
    t0 = time.perf_counter(); gpu = 0.0
    for _ in range(n):
        cur = eng.get_argmax()
        eng.pre_step(cur); st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, wall_tok_s=n / wall, gpu_ms_per_tok=gpu / n, gpu_tok_s=1000.0 * n / gpu,
                tokens=n)


@torch.no_grad()
def eager_loop(eng, n=128):
    st = torch.cuda.Event(True); en = torch.cuda.Event(True)
    t0 = time.perf_counter(); gpu = 0.0
    for _ in range(n):
        cur = eng.get_argmax()
        eng._forward_ops()
        st.record(); en.record(); torch.cuda.synchronize()
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, wall_tok_s=n / wall, gpu_ms_per_tok=gpu / n, gpu_tok_s=1000.0 * n / gpu, tokens=n)


@torch.no_grad()
def bench_k0(tier, ckpt, out_path, ctxs=(128, 2048, 8192), gen=128, max_ctx=8448):
    tag = '225' if tier == '2.25' else '30'
    tok = C.load_qwen4_tok()
    ids_all = tok.encode(TEXT, add_special_tokens=False)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    eng = Qwen4Engine(str(ckpt), verbose=False, kv_dtype='bf16', max_ctx=max_ctx,
                      model_dir=str(C.BASE), engram_offload='ram',
                      prefill_head_alias=(tier == '3.0'))
    load_s = time.time() - t0
    eng.reset_state(); gid = id(eng.capture_graph()); eng.reset_state()
    for ctx in ctxs:
        eng.reset_state()
        t0 = time.perf_counter()
        seg0 = 2048 if tier == '3.0' else ctx
        for s0 in range(0, ctx, seg0):
            e0 = min(ctx, s0 + seg0)
            eng.prefill_chunked(ids_all[s0:e0], chunk_size=256, resume=(s0 > 0))
        torch.cuda.synchronize(); pre_s = time.perf_counter() - t0
        for _a in ('_w_scratch', '_w_scratch_lo'):
            if hasattr(eng, _a):
                delattr(eng, _a)
        torch.cuda.empty_cache()
        pos0 = int(eng.pos.item()); kv0 = int(eng.kv_len.item())
        # snapshot state
        st_tensors = [eng.pos, eng.kv_len]
        for lay in eng.layers:
            if lay['type'] == 'gdn': st_tensors += [lay['ssm_state'], lay['conv_state']]
            else: st_tensors += [lay['kcache'], lay['vcache'], lay['group_keys'], lay['tail']]
            if lay['has_ple']: st_tensors.append(lay['ple_conv_state'])
        snap = [t.detach().cpu().clone() for t in st_tensors]
        def restore():
            for t, s in zip(st_tensors, snap): t.copy_(s)
            eng.hist = eng.hist[:2 + pos0]
        restore()
        for _ in range(8):
            cur = int(eng.get_argmax()); eng.run_token(cur, use_graph=True, sync=True)
        g_res = graph_loop(eng, gen)
        pos_a = int(eng.pos.item()); kv_a = int(eng.kv_len.item())
        restore(); cur = int(eng.get_argmax())
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
        lg_g = eng.logits.detach().clone(); arg_g = int(eng.get_argmax())
        restore(); eng.pre_step(cur); eng._forward_ops(); torch.cuda.synchronize()
        lg_e = eng.logits.detach().clone(); arg_e = int(eng.get_argmax())
        mx, rel, cos = cmp_logits(lg_g, lg_e)
        restore()
        for _ in range(8):
            cur = int(eng.get_argmax()); eng.run_token(cur, use_graph=False, sync=True)
        e_res = eager_loop(eng, gen)
        peak_a = torch.cuda.max_memory_allocated() / 2**30
        peak_r = torch.cuda.max_memory_reserved() / 2**30
        rec = dict(kind='bench_k0_149', tier=tier, ckpt=str(ckpt), zero_pickle=True,
                   kv_dtype='bf16', ctx=ctx, max_ctx=max_ctx, load_s=round(load_s, 2),
                   prefill_s=round(pre_s, 4), prefill_tok_s=round(ctx / max(pre_s, 1e-9), 2),
                   graph_vs_eager_logit_maxdiff=mx, graph_vs_eager_logit_rel=rel,
                   graph_vs_eager_logit_cos=cos, graph_vs_eager_argmax_match=bool(arg_g == arg_e),
                   dynamic_pos_ok=bool(pos_a == pos0 + 8 + gen), dynamic_kv_ok=bool(kv_a == pos_a),
                   graph={k: (round(v, 5) if isinstance(v, float) else v) for k, v in g_res.items()},
                   eager={k: (round(v, 5) if isinstance(v, float) else v) for k, v in e_res.items()},
                   peak_vram_gib=round(peak_a, 4), peak_reserved_gib=round(peak_r, 4))
        C.append(out_path, rec)
        print(f'[bench149:{tag}] K0 ctx {ctx} graph {g_res["wall_tok_s"]:.2f} tok/s eager {e_res["wall_tok_s"]:.2f}', flush=True)
        del snap, lg_g, lg_e; gc.collect(); torch.cuda.empty_cache()
    del eng; gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def bench_prefill(tier, ckpt, out_path, ctxs=(2048, 8192), seg=8192):
    tag = '225' if tier == '2.25' else '30'
    tok = C.load_qwen4_tok()
    ids_all = tok.encode(TEXT, add_special_tokens=False)
    eng = Qwen4Engine(str(ckpt), max_ctx=max(ctxs) + 64, kv_dtype='bf16', verbose=False,
                      model_dir=str(C.BASE), engram_offload='ram', prefill_head_alias=True,
                      kv_vram_fraction=1.0)
    try:
        eng.prefill_chunked(ids_all[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()
        for ctx in ctxs:
            walls = []; peaks = []
            outer_seg = 2048 if tier == '3.0' else seg
            for _ in range(2):
                eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter(); pos = 0
                while pos < ctx:
                    end = min(ctx, pos + outer_seg)
                    eng.prefill_chunked(ids_all[pos:end], chunk_size=min(8192, outer_seg), resume=(pos > 0))
                    pos = end
                torch.cuda.synchronize(); walls.append(time.perf_counter() - t0)
                peaks.append(torch.cuda.max_memory_allocated() / 2**30)
            wall = min(walls)
            rec = dict(kind='prefill149', tier=tier, ckpt=str(ckpt), ctx=ctx, seg=seg,
                       chunk_size=8192, head_alias_requested=True,
                       head_alias_effective=bool(getattr(eng, '_head_alias', False)),
                       walls_s=[round(w, 4) for w in walls],
                       wall_s=round(wall, 4), tok_s=round(ctx / max(wall, 1e-9), 2),
                       peak_alloc_gib=round(max(peaks), 4))
            C.append(out_path, rec)
            print(f'[bench149:{tag}] prefill ctx {ctx} {rec["tok_s"]:.1f} tok/s peak {rec["peak_alloc_gib"]:.2f} GiB', flush=True)
    finally:
        del eng; gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def bench_prompt(sess, prompt, n=128, warm=16):
    sess.prefill_cached(prompt, chunk_size=256, cache=None, sync=True, sample=False)
    def one():
        em, _ = sess.step()
        return em
    got = 0
    while got < warm: got += len(one())
    s0 = len(sess.stats); emitted = 0; out = []
    t0 = time.perf_counter()
    while emitted < n:
        em = one(); out.extend(em); emitted += len(em)
    wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    rounds = len(sts)
    if not sts: return None
    def avg(k): return sum(float(s.get(k, 0.0)) for s in sts) / rounds
    return dict(tok_s=round(n / wall, 3), wall_s=round(wall, 4), target_tokens=n,
                emitted=emitted, rounds=rounds, tau=round(emitted / max(1, rounds), 4),
                draft_ms=round(avg('draft_ms') if 'draft_ms' in sts[0] else
                               (avg('df_draft_ms') + avg('mtp_draft_ms') + avg('mtp_update_ms')), 4),
                verify_ms=round(avg('verify_ms'), 4), step_ms=round(wall / max(1, rounds) * 1000.0, 4))


@torch.no_grad()
def bench_spec(tier, ckpt, out_path, n_prompts=8, n=128, spec_modes=None):
    tag = '225' if tier == '2.25' else '30'
    from common137 import load_24_prompts
    p24 = load_24_prompts()
    # balanced 8 prompts: indices 0..7 cover domains; use all 8 first
    plist = p24[:n_prompts]
    eng = Qwen4Engine(str(ckpt), max_ctx=2048, kv_dtype='bf16', verbose=False,
                      model_dir=str(C.BASE), engram_offload='ram',
                      prefill_head_alias=(tier == '3.0'))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    if getattr(eng, '_head_alias', False):
        eng.ensure_head_gpu()
        eng._dflash_prefill_offload = (tier == '3.0')
        torch.cuda.synchronize()
    mtp = None; df = None
    modes = spec_modes or ('exp135_hybrid_mtp', 'dflash2_fixed_m8', 'dflash2_dspark')
    for mode in modes:
        if mode == 'exp135_hybrid_mtp':
            if mtp is None:
                mtp = Qwen4MTP(eng, MTP_PATH, max_ctx=2048, kv_mode=1, verbose=False)
            sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False, conf_thresh=0.94,
                                    suffix_draft=True, kmax=5)
            sess.eng.capture_h_stack = True; sess.prewarm()
        else:
            if mtp is not None:
                del mtp; mtp = None; gc.collect(); torch.cuda.empty_cache()
            if df is None:
                df = Qwen4DFlash2(eng, model_dir=DF_DIR, quant='bf16')
            thr = DSPARK_THRESH if mode == 'dflash2_dspark' else None
            sess = Qwen4DFlashSession(eng, df, mtp=None, spec_mode='dflash2',
                                      dspark_thresh=thr, verbose=False)
            sess.prewarm(all_m=(thr is not None))
        toks = []; taus = []; drafts = []; verifies = []
        for pi, p in enumerate(plist):
            r = bench_prompt(sess, p['prompt'], n=n)
            if r is None: continue
            C.append(out_path, dict(kind='bench_spec149', tier=tier, ckpt=str(ckpt),
                                    mode=mode, prompt_idx=pi, domain=p.get('domain'),
                                    prompt_tokens=p['prompt_tokens'], **r))
            toks.append(r['tok_s']); taus.append(r['tau']); drafts.append(r['draft_ms']); verifies.append(r['verify_ms'])
        if toks:
            rec = dict(kind='bench_spec_summary149', tier=tier, ckpt=str(ckpt), mode=mode,
                       n_prompts=len(toks), tok_s=round(sum(toks)/len(toks), 3),
                       tau=round(sum(taus)/len(taus), 4),
                       draft_ms=round(sum(drafts)/len(drafts), 4),
                       verify_ms=round(sum(verifies)/len(verifies), 4),
                       target_tokens=n)
            C.append(out_path, rec)
            print(f'[bench149:{tag}] spec {mode} tok/s {rec["tok_s"]:.1f} tau {rec["tau"]:.2f}', flush=True)
        del sess; gc.collect(); torch.cuda.empty_cache()
    del mtp, df, eng; gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.25', '3.0'], required=True)
    ap.add_argument('--parts', default='k0,prefill,spec')
    ap.add_argument('--out', default=None)
    ap.add_argument('--spec-modes', default=None)
    args = ap.parse_args()
    tag = '225' if args.tier == '2.25' else '30'
    ckpt = C.CKPT_225 if args.tier == '2.25' else C.CKPT_30
    out = Path(args.out) if args.out else C.RES / f'step4_bench_{tag}.jsonl'
    parts = args.parts.split(',')
    if out.exists() and set(parts) == {'k0', 'prefill', 'spec'}:
        out.unlink()
    if 'k0' in parts: bench_k0(args.tier, ckpt, out)
    if 'prefill' in parts: bench_prefill(args.tier, ckpt, out)
    if 'spec' in parts:
        sm = [x for x in args.spec_modes.split(',') if x] if args.spec_modes else None
        bench_spec(args.tier, ckpt, out, spec_modes=sm)
    print(f'STEP4 BENCH {tag} DONE', flush=True)


if __name__ == '__main__':
    main()
