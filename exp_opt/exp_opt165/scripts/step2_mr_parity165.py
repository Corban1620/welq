"""exp165 Step 2: MR8/MR16 graph parity + staged M=16 early-exit equivalence."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import numpy as np, torch
import common165 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WMAA_BUILD)


@torch.no_grad()
def main():
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlashSession
    out = C.RES / 'step2_mr_parity165.jsonl'
    if out.exists(): out.unlink()
    tok = C.load_tok()
    suite = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    r0 = suite[0]
    msgs = [m for m in r0['messages'] if m['role'] in ('system', 'user')]
    txt = C.render_muse(tok, msgs[:2] if len(msgs) >= 2 else msgs, add_generation_prompt=True)
    ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']][-64:]
    if len(ids) < 16:
        ids = ids + [200000] * (16 - len(ids))
    ids64 = ids[:64]
    eng = MuseEngine(str(C.CKPT), max_ctx=2048, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.ensure_mr(); eng.capture_mr_graphs((2, 4, 8, 16))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    # single-row sequential reference over ids64
    single_lg = []; single_taps = []
    for t in ids64:
        eng.pre_step(t); eng.graph.replay()
        single_lg.append(eng.logits.detach().float().clone())
        single_taps.append(eng.tap_dev.detach().clone())
    torch.cuda.synchronize()
    ok_all = True
    for MR, Ntok in ((8, 40), (16, 64)):
        eng.reset_state()
        for lay in eng.layers:
            lay['kc'].zero_(); lay['vc'].zero_()
        batch_lg = []; batch_taps = []
        for pos in range(0, Ntok, MR):
            chunk = ids64[pos:pos + MR]
            assert len(chunk) == MR, (pos, len(chunk), MR)
            eng.batch_forward(chunk, pos)
            eng.commit_mr_batch(pos, len(chunk))
            torch.cuda.synchronize()
            for j in range(len(chunk)):
                batch_lg.append(eng.mr_logits[j].detach().float().clone())
                batch_taps.append(eng.mr_tap[:, j, :].detach().clone())
        rows = []
        for i in range(Ntok):
            a = single_lg[i]; b = batch_lg[i]
            cos = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
            md = float((a - b).abs().max().item())
            am = bool(int(a.argmax()) == int(b.argmax()))
            tmax = float((single_taps[i].float() - batch_taps[i].float()).abs().max().item())
            ok = bool(am and cos >= 0.99999)
            ok_all = ok_all and ok
            rows.append(dict(MR=MR, pos=i, argmax_match=am, cos=round(cos, 8),
                             max_abs=round(md, 6), tap_max_abs=round(tmax, 6), pass_all=ok))
        C.append(out, dict(kind='mr_parity_summary165', MR=MR, positions=len(rows),
                           tok_match=sum(r['argmax_match'] for r in rows),
                           min_cos=min(r['cos'] for r in rows), max_abs=max(r['max_abs'] for r in rows),
                           max_tap_abs=max(r['tap_max_abs'] for r in rows),
                           pass_all=all(r['pass_all'] for r in rows)))
        print('MR PARITY165', MR, 'PASS' if all(r['pass_all'] for r in rows) else 'FAIL',
              sum(r['argmax_match'] for r in rows), '/', len(ids), 'mincos', min(r['cos'] for r in rows),
              flush=True)
    # ---------------- staged M=16 verification equivalence ----------------
    # Build prefix KV state ids64 then greedy target continuation tokens from pending.
    eng.reset_state()
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_()
    for pos in range(0, 64, 8):
        eng.batch_forward(ids64[pos:pos + 8], pos); eng.commit_mr_batch(pos, 8)
    eng.pos.fill_(64)
    pending = 200000
    base_kv = [(lay['kc'].detach().cpu().clone(), lay['vc'].detach().cpu().clone()) for lay in eng.layers]
    def restore_base():
        for lay, (k, v) in zip(eng.layers, base_kv):
            lay['kc'].copy_(k); lay['vc'].copy_(v)
    # greedy target continuation from base state: toks[0] = argmax after pending,
    # toks[j] = argmax after toks[j-1]
    restore_base(); eng.pos.fill_(64)
    toks = []
    prev = int(pending)
    for j in range(17):
        eng.pre_step(prev); eng.graph.replay(); torch.cuda.synchronize()
        nxt = int(eng.logits.argmax().item())
        toks.append(nxt)
        prev = nxt
    sess = MuseDFlashSession(eng, None, spec_mode='lookup', max_draft=1, lookup=True)
    cases = [
        ('all_accept', [toks[i] for i in range(15)], 15, 16, int(toks[15])),
        ('reject_stageA_r2', [toks[i] if i != 2 else (toks[2] ^ 1) for i in range(15)], 2, 3, int(toks[2])),
        ('reject_stageA_r7', [toks[i] if i != 7 else (toks[7] ^ 1) for i in range(15)], 7, 8, int(toks[7])),
        ('reject_stageB_r10', [toks[i] if i != 10 else (toks[10] ^ 1) for i in range(15)], 10, 11, int(toks[10])),
        ('reject_stageB_r14', [toks[i] if i != 14 else (toks[14] ^ 1) for i in range(15)], 14, 15, int(toks[14])),
    ]
    for name, drafts, exp_acc, exp_P, exp_bonus in cases:
        inputs = [int(pending)] + [int(x) for x in drafts]
        restore_base()
        eng.mr_pos_val = 64
        try:
            acc_n, P_n, bonus_n, taps_n = sess._verify_batch(inputs, drafts, 64, 0.0, 0.95, 0, None)
        except Exception as e:
            acc_n = P_n = bonus_n = None
            print('native verify failed?', e, flush=True)
        restore_base()
        # ensure session/engine state before staged
        acc_s, P_s, bonus_s, taps_s = sess._verify_staged(inputs, drafts, 64, 0.0, 0.95, 0, None)
        ok = bool(acc_s == exp_acc and P_s == exp_P and bonus_s == exp_bonus and
                  acc_n == acc_s and P_n == P_s and bonus_n == bonus_s)
        tapdiff = float((taps_s.float() - taps_n.float()).abs().max().item()) if (taps_s is not None and taps_n is not None and taps_s.shape == taps_n.shape) else None
        rec = dict(kind='staged_m16_parity165', case=name, expected_acc=int(exp_acc),
                   expected_P=int(exp_P), expected_bonus=int(exp_bonus),
                   staged_acc=int(acc_s), staged_P=int(P_s), staged_bonus=int(bonus_s),
                   native_acc=(None if acc_n is None else int(acc_n)),
                   native_P=(None if P_n is None else int(P_n)),
                   native_bonus=(None if bonus_n is None else int(bonus_n)),
                   tap_max_abs_diff=tapdiff, pass_all=ok)
        ok_all = ok_all and ok
        C.append(out, rec)
        print('[staged165]', name, 'staged', acc_s, P_s, bonus_s, 'native', acc_n, P_n, bonus_n,
              'expected', exp_acc, exp_P, exp_bonus, 'pass', ok, 'tapdiff', tapdiff, flush=True)
    # verify staged used MR8 graph (not MR16) by construction; record monotonic
    C.append(out, dict(kind='mr_parity_summary_global165', pass_all=ok_all))
    print('MR_PARITY165', 'PASS' if ok_all else 'FAIL', flush=True)
    if not ok_all:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
