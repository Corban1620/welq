"""exp165 Step 2: lossless greedy parity (all modes) + exact sampled rejection MC."""
from __future__ import annotations
import os, sys, json, time, math, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import numpy as np, torch
import common165 as C

PROMPTS = [
    "Write a concise Python function that merges two sorted integer lists into one sorted list without using itertools. Include two example calls.",
    "You are an API assistant. Generate a JSON array of four tool calls named get_weather for Paris, London, Tokyo and Rome with fields city and units. Output only JSON.",
]


@torch.no_grad()
def greedy_k0_snapshot(eng, snap, n):
    for lay, (k, v) in zip(eng.layers, snap['kv']):
        lay['kc'].copy_(k); lay['vc'].copy_(v)
        if 'ks' in lay:
            lay['ks'].zero_(); lay['vs'].zero_()
    eng.pos.fill_(int(snap['pos']))
    cur = int(snap['pending'])
    out = []
    for _ in range(n):
        out.append(int(cur))
        eng.step(int(cur), use_graph=True)
        cur = eng.get_argmax()
    return out


@torch.no_grad()
def capture_snapshot(eng, df, sess, ids):
    kv = [(lay['kc'].detach().cpu().clone(), lay['vc'].detach().cpu().clone()) for lay in eng.layers]
    ctx = [(lay['ctx_k'].detach().cpu().clone(), lay['ctx_v'].detach().cpu().clone()) for lay in df.layers] if df is not None else []
    return dict(kv=kv, ctx=ctx,
                ctx_pos=df.ctx_pos.detach().cpu().clone() if df is not None else None,
                df_pos=int(df.pos) if df is not None else 0,
                taps_count=int(df.taps_count) if df is not None else 0,
                pos=int(sess.pos), pending=int(sess.pending), prompt_ids=list(ids))


@torch.no_grad()
def restore_engine(eng, snap):
    for lay, (k, v) in zip(eng.layers, snap['kv']):
        lay['kc'].copy_(k); lay['vc'].copy_(v)
        if 'ks' in lay:
            lay['ks'].zero_(); lay['vs'].zero_()


@torch.no_grad()
def restore_session(eng, df, sess, snap):
    restore_engine(eng, snap)
    if df is not None and sess is not None and sess.dflash is not None:
        for lay, (k, v) in zip(df.layers, snap['ctx']):
            lay['ctx_k'].copy_(k); lay['ctx_v'].copy_(v)
        df.ctx_pos.copy_(snap['ctx_pos'])
        df.pos = snap['df_pos']; df.taps_count = snap['taps_count']
    if sess is not None:
        sess.pos = int(snap['pos']); sess.pending = int(snap['pending'])
        sess._seq = list(snap['prompt_ids'])
        sess._fallback_active = bool(sess._force_m1_env)
        sess._dflash_hist = []
        sess._m8_cooldown_left = 0
        sess._lookup_confirmed = False
        sess._lookup_fail_streak = 0
        sess._lookup_cooldown_left = 0
        sess._lookup_emit_hist = []; sess._lookup_step_hist = []
        sess._tau_ema = None
        if sess.lookup is not None:
            sess.lookup.reset(snap['prompt_ids'])


@torch.no_grad()
def main():
    t_all = time.time()
    out = C.RES / 'step2_lossless165.jsonl'
    if out.exists(): out.unlink()
    os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WMAA_BUILD)
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession, filtered_probs
    tok = C.load_tok()
    prompts = []
    for text in PROMPTS:
        txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
        prompts.append([int(x) for x in tok(txt, add_special_tokens=False)['input_ids']])
    eng = MuseEngine(str(C.CKPT), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=True)
    print('[lossless165] loaded target+draft vram', round(torch.cuda.memory_allocated() / 2 ** 30, 3), flush=True)
    base_sess = MuseDFlashSession(eng, df, spec_mode='dflash', dspark_thresh=None,
                                  max_draft=15, lookup=True)
    snaps = []
    for i, ids in enumerate(prompts):
        base_sess.prefill_cached(ids, sample=False)
        base_sess.ensure_m1_calibrated(base_sess.pos, base_sess.pending)
        snaps.append(capture_snapshot(eng, df, base_sess, ids))
        print(f'[lossless165] snapshot prompt {i} tokens {len(ids)} pos {snaps[-1]["pos"]}', flush=True)
    refs = {}
    for i in range(len(prompts)):
        refs[i] = greedy_k0_snapshot(eng, snaps[i], 128)
        print(f'[lossless165] K0 prompt {i} done', flush=True)
    mode_specs = [
        ('lookup', None, dict(spec_mode='lookup', max_draft=7, lookup=True)),
        ('dflash_m8', df, dict(spec_mode='dflash', max_draft=7, lookup=True)),
        ('dflash_m16', df, dict(spec_mode='dflash', max_draft=15, lookup=True)),
        ('dflash_dspark_m16', df, dict(spec_mode='dflash', dspark_thresh=0.3, max_draft=15, lookup=True)),
        ('auto', df, dict(spec_mode='auto', dspark_thresh=0.3, max_draft=15, lookup=True)),
    ]
    all_pass = True
    mc_specs = []
    for label, use_df, kw in mode_specs:
        sess = MuseDFlashSession(eng, use_df, **kw)
        # ensure calibration available before restoring (calibration may write KV at pos; restore wipes)
        restore_session(eng, df, sess, snaps[0])
        sess.ensure_m1_calibrated(sess.pos, sess.pending)
        tot_match = 0; tot_tok = 0; per = {}; sts_all = []
        for i, ids in enumerate(prompts):
            restore_session(eng, df, sess, snaps[i])
            toks_out = []; s0 = len(sess.stats)
            while len(toks_out) < 128:
                em, rec = sess.step(temperature=0.0)
                toks_out.extend(em)
            toks_out = toks_out[:128]
            ref = refs[i]
            m = sum(int(a == b) for a, b in zip(toks_out, ref))
            sts = sess.stats[s0:]
            per[i] = dict(tokens=128, match=m, pass_exact=bool(m == 128), rounds=len(sts),
                          dedup=sum(int(x['emitted']) for x in sts),
                          accepted=sum(x['accepted_drafts'] for x in sts),
                          tau=round(128 / max(1, len(sts)), 4),
                          fallback_rounds=sum(1 for x in sts if x['suffix_source'] == 'target_m1'),
                          lookup_rounds=sum(1 for x in sts if x['suffix_source'] in ('lookup', 'agree')),
                          staged_rounds=sum(1 for x in sts if x.get('staged_m16')),
                          mean_draft_ms=round(float(np.mean([x['draft_ms'] for x in sts])), 3))
            tot_match += m; tot_tok += 128; sts_all += sts
            if m != 128:
                print(f'[lossless165] {label} prompt {i} MISMATCH {m}/128 out={toks_out[:20]} ref={ref[:20]}', flush=True)
        rec = dict(kind='greedy_parity165', mode=label, resolved_mode=sess.resolved_spec_mode,
                   requested_mode=sess.spec_mode_requested,
                   prompts=2, tokens_per_prompt=128, total_tokens=tot_tok,
                   match_tokens=tot_match, pass_256=bool(tot_match == 256 and tot_tok == 256),
                   mean_tau=round(sum(x['emitted'] for x in sts_all) / max(1, len(sts_all)), 4),
                   mean_k_drafted=round(float(np.mean([x['K_drafted'] for x in sts_all])), 3),
                   fallback_rounds=sum(1 for x in sts_all if x['suffix_source'] == 'target_m1'),
                   lookup_rounds=sum(1 for x in sts_all if x['suffix_source'] in ('lookup', 'agree')),
                   staged_rounds=sum(1 for x in sts_all if x.get('staged_m16')),
                   per_prompt=per)
        C.append(out, rec); all_pass = all_pass and rec['pass_256']
        print('[lossless165]', label, tot_match, '/', tot_tok, 'tau', rec['mean_tau'],
              'fallback', rec['fallback_rounds'], 'lookup', rec['lookup_rounds'],
              'staged', rec['staged_rounds'], flush=True)
        mc_specs.append((label, kw))

    # ---------------- sampled exact rejection MC (T=1.0 top_p=.95 top_k=64) ----------------
    # Choose a real prompt state with a non-degenerate target distribution (support>1)
    # by advancing a few sampled target tokens from snapshot 0, then test exact rejection
    # of each mode's actual draft token with N=2000 draws.
    N = 2000; T = 1.0; TOPP = 0.95; TOPK = 64
    snap = snaps[0]
    restore_engine(eng, snap)
    pos = int(snap['pos']); pending = int(snap['pending'])
    adv_gen = torch.Generator(device=eng.dev).manual_seed(16577)
    chosen = None
    adv_tokens = []
    for step in range(16):
        eng.batch_forward([pending, pending], pos)
        lm0 = eng.mr_logits[0].detach().float().clone()
        p0 = filtered_probs(lm0, T, TOPP, TOPK)
        supp = int((p0 > 0).sum().item())
        if supp >= 2:
            chosen = (pos, pending, lm0, supp)
            break
        eng.commit_mr_batch(pos, 1)
        nxt = int(torch.multinomial(p0, 1, generator=adv_gen).item())
        adv_tokens.append(int(pending))
        pending = nxt; pos += 1
    if chosen is None:
        chosen = (pos, pending, lm0, int((p0 > 0).sum().item()))
    ch_pos, ch_pending, ch_logits, ch_support = chosen
    kv_state = [(lay['kc'].detach().cpu().clone(), lay['vc'].detach().cpu().clone()) for lay in eng.layers]
    def restore_chosen():
        for lay, (k, v) in zip(eng.layers, kv_state):
            lay['kc'].copy_(k); lay['vc'].copy_(v)
    # draft tokens per mode at the chosen state (actual mode proposal where applicable)
    restore_chosen()
    df_drafts, _conf = df.draft(ch_pending, ch_pos)
    from welq.engine.lookup import LookupEngine
    le = LookupEngine(mode='on', base_width=3, abs_width=7, burst_width=7)
    le.reset([11, 12, 13, 14, 15, 16, 7, 8, 9, 11, 12, 13, 14, 15, 16])
    info = le.propose(11, max_k=7)
    lookup_draft = int(info.tokens[0]) if info is not None and info.tokens else int(df_drafts[0])
    mode_drafts = {}
    for label, use_df, kw in mode_specs:
        if label == 'lookup':
            mode_drafts[label] = lookup_draft
        elif label == 'dflash_m8':
            d8, _ = df.draft(ch_pending, ch_pos)
            mode_drafts[label] = int(d8[0])
        else:
            mode_drafts[label] = int(df_drafts[0])
    for label, use_df, kw in mode_specs:
        draft_tok = int(mode_drafts[label])
        restore_chosen()
        eng.batch_forward([ch_pending, draft_tok], ch_pos)
        lm = eng.mr_logits[:2].detach().clone()
        p = filtered_probs(lm[0], T, TOPP, TOPK)
        sess = MuseDFlashSession(eng, use_df, **kw)
        hist = torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
        gen = torch.Generator(device=p.device).manual_seed(165000 + len(label))
        nd = 0; rej_count = 0
        for trial in range(N):
            acc, rej, bonus = sess._verify_logits(lm, [draft_tok], True, T, TOPP, TOPK, gen)
            if rej and acc == 0:
                tok_out = int(bonus); rej_count += 1
            else:
                tok_out = draft_tok
            hist[tok_out] += 1.0; nd += 1
        h = hist / float(nd)
        tv = 0.5 * float((h - p).abs().sum().item())
        topv, topi = torch.topk(p, 5)
        top5 = float((h[topi] - topv).abs().max().item())
        p_draft = float(p[draft_tok].item())
        rec = dict(kind='lossless_mc165', mode=label, N=N, temperature=T, top_p=TOPP,
                   top_k=TOPK, state_pos=int(ch_pos), state_support=int(ch_support),
                   draft_token=draft_tok, p_draft=round(p_draft, 8),
                   rejection_fraction=round(rej_count / float(N), 4),
                   support_p=int((p > 0).sum().item()), tv=round(tv, 6),
                   top5_prob_err_max=round(top5, 6),
                   expected_tv_noise=round(0.5 * math.sqrt(2.0 / (math.pi * N)) *
                                           float(torch.sqrt(p * (1.0 - p)).sum().item()), 6),
                   pass_tv=bool(tv <= 0.03), pass_top5=bool(top5 <= 0.015),
                   pass_all=bool(tv <= 0.03 and top5 <= 0.015 and int(ch_support) > 1))
        C.append(out, rec); all_pass = all_pass and rec['pass_all']
        print('[lossless165] MC', label, 'support', rec['support_p'], 'p_draft', rec['p_draft'],
              'rej', rec['rejection_fraction'], 'tv', rec['tv'], 'top5', rec['top5_prob_err_max'],
              'pass', rec['pass_all'], flush=True)
    # Also verify support-probability exactness of the vectorized top-k filter vs reference.
    restore_chosen()
    eng.batch_forward([ch_pending, draft_tok], ch_pos)
    lm = eng.mr_logits[:2].detach().clone()
    sess = MuseDFlashSession(eng, None, spec_mode='lookup', max_draft=1, lookup=True)
    ii, pr = sess._topk_support(lm[:1], T, TOPP, TOPK)
    pref = filtered_probs(lm[0], T, TOPP, TOPK)
    pfast = torch.zeros_like(pref); pfast.scatter_(0, ii[0], pr[0])
    l1 = float((pfast - pref).abs().sum().item())
    C.append(out, dict(kind='support_filter_check165', l1_error=round(l1, 8),
                       pass_all=bool(l1 < 1e-5)))
    all_pass = all_pass and (l1 < 1e-5)
    print('LOSSLESS165', 'PASS' if all_pass else 'FAIL', 'wall', round(time.time() - t_all, 1), flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
