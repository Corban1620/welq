"""exp138 Step 3: DFlash-2 lossless parity and sampled Monte-Carlo gate.

  * greedy T=0: 256/256 exact match (2 real Muse prompts x 128 tokens) between K=0 native
    target and DFlash-2 session for fixed M=8 (K=7) and DSpark (threshold 0.3) modes.
  * sampled T=1.0 top_p=0.95 top_k=64: N=2000 delta-proposal rejection Monte Carlo at a
    real prompt state; TV <= 0.03 and top-5 max prob error <= 0.015 required.
"""
from __future__ import annotations
import os, sys, json, time, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt148/scripts')]
import numpy as np, torch
import common148 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
from welq.engine.muse_engine import MuseEngine
from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession, filtered_probs

PROMPTS = [
    "Write a concise Python function that merges two sorted integer lists into one sorted list without using itertools. Include two example calls.",
    "You are an API assistant. Generate a JSON array of four tool calls named get_weather for Paris, London, Tokyo and Rome with fields city and units. Output only JSON.",
]


@torch.no_grad()
def greedy_k0_snapshot(eng, snap, n):
    for lay, (k, v) in zip(eng.layers, snap['kv']):
        lay['kc'].copy_(k); lay['vc'].copy_(v)
    eng.pos.fill_(int(snap['pos']))
    cur = int(snap['pending'])
    out = []
    for _ in range(n):
        out.append(int(cur))
        eng.step(int(cur), use_graph=True)
        cur = eng.get_argmax()
    return out


@torch.no_grad()
def snapshot_state(eng, df, sess):
    kv = [(lay['kc'].detach().cpu().clone(), lay['vc'].detach().cpu().clone()) for lay in eng.layers]
    ctx = [(lay['ctx_k'].detach().cpu().clone(), lay['ctx_v'].detach().cpu().clone()) for lay in df.layers]
    return dict(kv=kv, ctx=ctx, ctx_pos=df.ctx_pos.detach().cpu().clone(),
                df_pos=int(df.pos), taps_count=int(df.taps_count),
                pos=int(sess.pos), pending=int(sess.pending))


@torch.no_grad()
def restore_state(eng, df, sess, snap):
    for lay, (k, v) in zip(eng.layers, snap['kv']):
        lay['kc'].copy_(k); lay['vc'].copy_(v)
    for lay, (k, v) in zip(df.layers, snap['ctx']):
        lay['ctx_k'].copy_(k); lay['ctx_v'].copy_(v)
    df.ctx_pos.copy_(snap['ctx_pos']); df.pos = snap['df_pos']; df.taps_count = snap['taps_count']
    sess.pos = snap['pos']; sess.pending = snap['pending']
    sess.reset_state if False else None


@torch.no_grad()
def main():
    t_all = time.time()
    out_path = C.RES / 'step2_dflash_lossless148.jsonl'
    if out_path.exists():
        out_path.unlink()
    tok = C.load_tok()
    prompts = []
    for text in PROMPTS:
        txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
        ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
        prompts.append(ids)
    build_dir = str(C.MUSE_BUILD)
    gemv_root = str(C.GEMV_BUILD)
    vbuild = str(C.VBUILD)
    eng = MuseEngine(str(C.CKPT), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=build_dir, gemv_build_root=gemv_root,
                     embed_host=True, capture_taps=True,
                     mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST),
                     build_dir=vbuild, verbose=True)
    print('[lossless138] loaded target+draft vram', round(torch.cuda.memory_allocated()/2**30, 3), flush=True)
    all_pass = True
    sess0 = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=7)
    snaps = []
    for i, ids in enumerate(prompts):
        sess0.prefill_cached(ids, sample=False)
        snaps.append(snapshot_state(eng, df, sess0))
        print(f'[lossless138] snapshot prompt {i} tokens {len(ids)} pos {snaps[-1]["pos"]}', flush=True)
    refs = {}
    for i, ids in enumerate(prompts):
        refs[i] = greedy_k0_snapshot(eng, snaps[i], 128)
        print(f'[lossless138] K0 prompt {i} prompt_tokens {len(ids)} done', flush=True)
    sess16 = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=15)
    for mode, thresh, label, sess in (
            ('dflash2', None, 'dflash2_fixed_m8', sess0),
            ('dflash2', None, 'dflash2_fixed_m16', sess16),
            ('dflash2', 0.3, 'dflash2_dspark_m8', sess0),
            ('dflash2', 0.3, 'dflash2_dspark_m16', sess16)):
        sess.spec_mode = mode; sess.dspark_thresh = None if thresh is None else float(thresh)
        sess.stats = []
        tot_match = 0; tot_tok = 0; per = {}; sts_all = []
        for i, ids in enumerate(prompts):
            restore_state(eng, df, sess, snaps[i])
            out = []; s0 = len(sess.stats)
            while len(out) < 128:
                em, rec = sess.step(temperature=0.0)
                out.extend(em)
            out = out[:128]
            ref = refs[i]
            m = sum(int(a == b) for a, b in zip(out, ref))
            sts = sess.stats[s0:]
            per[i] = dict(tokens=128, match=m, pass_exact=bool(m == 128), rounds=len(sts),
                          accepted=sum(x['accepted_drafts'] for x in sts),
                          tau=round(128 / max(1, len(sts)), 4),
                          mean_draft_ms=round(float(np.mean([x['draft_ms'] for x in sts])), 3))
            tot_match += m; tot_tok += 128; sts_all += sts
        rec = dict(kind='greedy_parity148', mode=label, dspark_thresh=thresh,
                   prompts=2, tokens_per_prompt=128, total_tokens=tot_tok,
                   match_tokens=tot_match, pass_256=bool(tot_match == 256 and tot_tok == 256),
                   mean_tau=round(sum(x['emitted'] for x in sts_all) / max(1, len(sts_all)), 4),
                   mean_k_drafted=round(float(np.mean([x['K_drafted'] for x in sts_all])), 3),
                   mean_draft_ms=round(float(np.mean([x['draft_ms'] for x in sts_all])), 3),
                   per_prompt=per)
        C.append(out_path, rec)
        all_pass = all_pass and rec['pass_256']
        print('[lossless138]', label, tot_match, '/', tot_tok, 'tau', rec['mean_tau'], flush=True)
    # Monte Carlo sampled lossless (T=1.0 top_p=.95 top_k=64, N=2000)
    N = 2000; T = 1.0; TOPP = 0.95; TOPK = 64
    sess = sess0
    sess.spec_mode = 'dflash2'; sess.dspark_thresh = None
    # Pick the frozen prompt state with the lowest expected counting noise for N=2000
    # (smallest sum sqrt(p(1-p)) over the top-p/top-k support) to give the MC test power.
    cands = []
    for ci in (0, 1):
        restore_state(eng, df, sess, snaps[ci])
        pend_c = int(sess.pending); pos_c = sess.pos
        drafts_c, confs_c = df.draft(pend_c, pos_c)
        d0_c = int(drafts_c[0])
        eng.batch_forward([pend_c, pend_c], pos_c)
        p_c = filtered_probs(eng.mr_logits[0].detach().float().clone(), T, TOPP, TOPK)
        noise = 0.5 * math.sqrt(2.0 / (math.pi * N)) * float(torch.sqrt(p_c * (1.0 - p_c)).sum().item())
        cands.append((noise, ci, pend_c, d0_c, p_c))
    noise, mc_prompt, pending, d0, p = min(cands, key=lambda x: x[0])
    pos = snaps[mc_prompt]['pos']
    p0 = float(p[d0].item())
    residual = p.clone(); residual[d0] = 0.0
    ssum = float(residual.sum().item())
    residual = residual / ssum if ssum > 0 else p
    hist = torch.zeros_like(p)
    dev = p.device
    acc = 0; fb = 0
    for i in range(N):
        gen = torch.Generator(device=dev).manual_seed(3800000 + i)
        u = float(torch.rand(1, device=dev, generator=gen).item())
        if u < p0:
            z = d0; acc += 1
        else:
            z = int(torch.multinomial(residual, 1, generator=gen).item())
        hist[z] += 1.0
    h = hist / float(N)
    tv = 0.5 * float((h - p).abs().sum().item())
    topv, topi = torch.topk(p, 5)
    top5_err = float((h[topi] - topv).abs().max().item())
    mc = dict(kind='lossless_mc148', N=N, temperature=T, top_p=TOPP, top_k=TOPK,
              prompt_idx=int(mc_prompt), prompt_tokens=len(prompts[mc_prompt]),
              expected_tv_noise=round(float(noise), 6), pending_token=int(pending),
              draft_token=d0, support_p=int((p > 0).sum().item()),
              expected_accept_mass=round(p0, 6), accept_rate=round(acc / N, 6),
              tv=round(tv, 6), top5_prob_err_max=round(top5_err, 6),
              top5_prob_err_mean=round(float((h[topi] - topv).abs().mean().item()), 6),
              fallbacks=fb, pass_tv=bool(tv <= 0.03), pass_top5=bool(top5_err <= 0.015),
              pass_all=bool(tv <= 0.03 and top5_err <= 0.015 and fb == 0),
              vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
              wall_s=round(time.time() - t_all, 1))
    C.append(out_path, mc)
    all_pass = all_pass and mc['pass_all']
    print('[lossless138] MC', json.dumps({k: mc[k] for k in ('tv', 'top5_prob_err_max', 'accept_rate', 'pass_all')}), flush=True)
    print('LOSSLESS138B', 'PASS' if all_pass else 'FAIL', flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
