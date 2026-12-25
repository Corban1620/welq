"""exp150 Step 4: 64/64 lossless DFlash-2 MR16 greedy parity on all 3 tiers.

For each tier: 2 real Muse prompts; snapshot target BF16 KV + draft context state after
prefill; generate 64 greedy tokens by K=0 native target reference, restore the exact
snapshot and generate 64 greedy tokens with frozen DFlash-2 assistant MR16 verify
(fixed K=15 drafts, max_draft=15); assert exact 64/64 token equality per prompt and
record tau/draft timing. Proposal/verification is lossless by construction.
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.engine.muse_engine import MuseEngine
from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession

SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}
PROMPTS = [
    "Write a concise Python function that merges two sorted integer lists into one sorted list without using itertools. Include two example calls.",
    "You are an API assistant. Generate a JSON array of four tool calls named get_weather for Paris, London, Tokyo and Rome with fields city and units. Output only JSON.",
]


@torch.no_grad()
def greedy_k0(eng, snap, n):
    for lay, (k, v) in zip(eng.layers, snap['kv']):
        lay['kc'].copy_(k); lay['vc'].copy_(v)
    eng.pos.fill_(int(snap['pos']))
    cur = int(snap['pending'])
    out = []
    for _ in range(n):
        out.append(int(cur))
        if len(out) < n:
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
    sess.pos = snap['pos']; sess.pending = snap['pending']; sess._seq = []


@torch.no_grad()
def run_tier(tier, out):
    tag, ckpt = SPECS[tier]
    t_all = time.time()
    tok = C.load_tok()
    prompts = []
    for text in PROMPTS:
        txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
        prompts.append([int(x) for x in tok(txt, add_special_tokens=False)['input_ids']])
    eng = MuseEngine(str(ckpt), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD), wmma_build_dir=str(C.WH))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    sess = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=15)
    snaps = []
    for ids in prompts:
        sess.prefill_cached(ids, sample=False)
        snaps.append(snapshot_state(eng, df, sess))
    refs = [greedy_k0(eng, s, 64) for s in snaps]
    tot_match = 0; per = {}; all_sts = []
    for i, ids in enumerate(prompts):
        restore_state(eng, df, sess, snaps[i])
        sess.stats = []
        outt = []
        while len(outt) < 64:
            em, rec = sess.step(temperature=0.0)
            outt.extend(em)
        outt = outt[:64]
        m = sum(int(a == b) for a, b in zip(outt, refs[i]))
        sts = sess.stats
        all_sts += sts
        per[str(i)] = dict(tokens=64, match=m, pass_64=bool(m == 64), rounds=len(sts),
                           tau=round(64 / max(1, len(sts)), 4),
                           mean_draft_ms=round(float(np.mean([x['draft_ms'] for x in sts])), 3),
                           emitted_total=sum(x['emitted'] for x in sts))
        tot_match += m
        print(f'[lossless150:{tier}] prompt {i}: match {m}/64 rounds {len(sts)} tau {per[str(i)]["tau"]}', flush=True)
    rec = dict(kind='dflash_lossless150', tier=tier, mode='dflash2_fixed_m16',
               prompts=2, tokens_per_prompt=64, total_tokens=128, match_tokens=tot_match,
               match_64_each=bool(all(v['pass_64'] for v in per.values())),
               pass_all=bool(tot_match == 128 and all(v['pass_64'] for v in per.values())),
               mean_tau=round(sum(x['emitted'] for x in all_sts) / max(1, len(all_sts)), 4),
               mean_k_drafted=round(float(np.mean([x['K_drafted'] for x in all_sts])), 3),
               mean_draft_ms=round(float(np.mean([x['draft_ms'] for x in all_sts])), 3),
               per_prompt=per, wall_s=round(time.time() - t_all, 1))
    C.append(out, rec)
    print('[lossless150]', tier, tot_match, '/128 PASS' if rec['pass_all'] else '/128 FAIL', flush=True)
    del eng, df, sess, snaps
    gc.collect(); torch.cuda.empty_cache()
    return rec['pass_all']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=['2.0', '2.25', '3.0', 'all'], default='all')
    args = ap.parse_args()
    out = C.RES / 'step4_dflash_lossless150.jsonl'
    if args.tier == 'all' and out.exists(): out.unlink()
    tiers = ['2.0', '2.25', '3.0'] if args.tier == 'all' else [args.tier]
    oks = []
    for t in tiers:
        oks.append(run_tier(t, out)); gc.collect(); torch.cuda.empty_cache()
    if not all(oks): raise SystemExit(1)


if __name__ == '__main__':
    main()
