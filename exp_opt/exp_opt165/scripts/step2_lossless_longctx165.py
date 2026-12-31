"""exp165 Step 2b: long-context (past sliding window 2048) greedy parity for all spec modes.

Catches the exp148/legacy MR unified-cache local-ring wrap bug (future batch rows
overwriting past slots before earlier rows attend).
"""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import numpy as np, torch
import common165 as C


@torch.no_grad()
def main():
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    out = C.RES / 'step2_lossless_longctx165.jsonl'
    if out.exists(): out.unlink()
    tok = C.load_tok()
    base = tok('The quick brown fox jumps over the lazy dog while noting technical details. ',
               add_special_tokens=False)['input_ids']
    txt = C.render_muse(tok, [{'role': 'user', 'content': 'Explain why the sky is blue in one sentence.'}],
                        add_generation_prompt=True)
    ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
    while len(ids) < 2048:
        ids.extend(base)
    ids = ids[:2048]
    eng = MuseEngine(str(C.CKPT), max_ctx=8192, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    base_sess = MuseDFlashSession(eng, df, spec_mode='auto', max_draft=15, dspark_thresh=None,
                                  lookup=True)
    base_sess.prefill_cached(ids, sample=False)
    base_sess.ensure_m1_calibrated(base_sess.pos, base_sess.pending)
    kv = [(lay['kc'].detach().cpu().clone(), lay['vc'].detach().cpu().clone()) for lay in eng.layers]
    dctx = [(lay['ctx_k'].detach().cpu().clone(), lay['ctx_v'].detach().cpu().clone()) for lay in df.layers]
    ctx_pos = df.ctx_pos.detach().cpu().clone(); df_pos = int(df.pos); taps = int(df.taps_count)
    pos0 = int(base_sess.pos); pending0 = int(base_sess.pending)

    def restore(eng_sample_taps=True):
        for lay, (k, v) in zip(eng.layers, kv):
            lay['kc'].copy_(k); lay['vc'].copy_(v)
        for lay, (k, v) in zip(df.layers, dctx):
            lay['ctx_k'].copy_(k); lay['ctx_v'].copy_(v)
        df.ctx_pos.copy_(ctx_pos); df.pos = df_pos; df.taps_count = taps

    @torch.no_grad()
    def k0_ref(n=64):
        restore()
        eng.pos.fill_(pos0)
        cur = pending0
        out_t = []
        for _ in range(n):
            out_t.append(int(cur))
            eng.pre_step(int(cur)); eng.graph.replay(); torch.cuda.synchronize()
            cur = int(eng.logits.argmax().item())
        return out_t

    ref = k0_ref(64)
    print('[longctx165] K0 ref ready', ref[:12], flush=True)
    ok_all = True
    specs = [
        ('dflash_m16_staged', df, dict(spec_mode='dflash', max_draft=15, lookup=False), True, None),
        ('dflash_m16_native', df, dict(spec_mode='dflash', max_draft=15, lookup=False), False, None),
        ('auto', df, dict(spec_mode='auto', max_draft=15, dspark_thresh=None, lookup=True), True, None),
        ('lookup', None, dict(spec_mode='lookup', max_draft=7, lookup=True), True, None),
        ('dflash_m8', df, dict(spec_mode='dflash', max_draft=7, lookup=False), True, None),
    ]
    for label, use_df, kw, staged, _ in specs:
        sess = MuseDFlashSession(eng, use_df, **kw)
        sess._staged_m16 = bool(staged)
        restore()
        sess.pos = pos0; sess.pending = pending0; sess._seq = list(ids)
        sess._fallback_active = bool(sess._force_m1_env); sess._dflash_hist = []
        sess._m8_cooldown_left = 0; sess._lookup_confirmed = False; sess._tau_ema = None
        sess._lookup_fail_streak = 0; sess._lookup_cooldown_left = 0; sess._lookup_emit_hist = []; sess._lookup_step_hist = []; sess._lookup_step_hist = []
        if sess.lookup is not None: sess.lookup.reset(ids)
        toks = []; s0 = len(sess.stats); t0 = time.perf_counter()
        while len(toks) < 64:
            em, rec = sess.step(temperature=0.0)
            toks.extend(em)
        wall = time.perf_counter() - t0
        toks = toks[:64]
        match = sum(int(a == b) for a, b in zip(toks, ref))
        sts = sess.stats[s0:]
        rec = dict(kind='longctx_parity165', mode=label, prompt_tokens=len(ids),
                   start_pos=pos0, target_tokens=64, match=match, pass_exact=bool(match == 64),
                   rounds=len(sts), tau=round(64 / max(1, len(sts)), 3),
                   fallback_rounds=sum(1 for x in sts if x['suffix_source'] == 'target_m1'),
                   lookup_rounds=sum(1 for x in sts if x['suffix_source'] in ('lookup', 'agree')),
                   staged_rounds=sum(1 for x in sts if x.get('staged_m16')),
                   wall_s=round(wall, 3))
        ok_all = ok_all and rec['pass_exact']
        C.append(out, rec)
        print('[longctx165]', label, match, '/64', 'tau', rec['tau'], 'pass', rec['pass_exact'], flush=True)
    C.append(out, dict(kind='longctx_summary165', pass_all=bool(ok_all)))
    print('LONGCTX165', 'PASS' if ok_all else 'FAIL', flush=True)
    if not ok_all: raise SystemExit(1)


if __name__ == '__main__':
    main()
