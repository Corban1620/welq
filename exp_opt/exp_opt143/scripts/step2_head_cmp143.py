"""exp143 Step2: compare --prefill-head-alias ON vs OFF at 2K/8K."""
from __future__ import annotations
import os, sys, json
sys.path[:0] = ['/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3',
                '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt143/scripts']
from pathlib import Path
import numpy as np
import common143 as C

OUT = C.RES / 'step2_head_cmp143.jsonl'


def main():
    if OUT.exists():
        OUT.unlink()
    rows = [json.loads(l) for l in open(C.RES / 'step2_head143.jsonl') if l.strip()]
    ref2k = np.load(C.WORK / 'ref_q4_2k143.npz')
    for n in (2048, 8192):
        a = np.load(C.WORK / f'head_1_{n}.npz')
        b = np.load(C.WORK / f'head_0_{n}.npz')
        la = a['logits']; lb = b['logits']
        cos = float(np.dot(la, lb) / (np.linalg.norm(la) * np.linalg.norm(lb) + 1e-30))
        maxabs = float(np.max(np.abs(la - lb)))
        tm = sum(int(x == y) for x, y in zip(a['tokens'], b['tokens']))
        # also compare 2K prefill logits/tokens against full-VRAM reference
        full_cos = None; full_maxabs = None; full_tokens = None
        if n == 2048:
            lr = ref2k['logits_pre']
            full_cos = float(np.dot(la, lr) / (np.linalg.norm(la) * np.linalg.norm(lr) + 1e-30))
            full_maxabs = float(np.max(np.abs(la - lr)))
            full_tokens = sum(int(x == y) for x, y in zip(a['tokens'], ref2k['tokens'][:32]))
        r1 = next(r for r in rows if r['alias'] and r['n'] == n)
        r0 = next(r for r in rows if (not r['alias']) and r['n'] == n)
        save = r0['peak_pre_gib'] - r1['peak_pre_gib']
        rec = dict(kind='head_cmp_143', n=n, tokens_match=tm, tokens=32,
                   alias_vs_noalias_cos=cos, alias_vs_noalias_maxabs=maxabs,
                   full_ref_cos=full_cos, full_ref_maxabs=full_maxabs,
                   full_ref_tokens_match=full_tokens,
                   peak_alias_gib=r1['peak_pre_gib'], peak_noalias_gib=r0['peak_pre_gib'],
                   peak_saving_gib=round(save, 4),
                   prefill_alias_tok_s=r1['prefill_tok_s'],
                   prefill_noalias_tok_s=r0['prefill_tok_s'],
                   budget_ok=bool(r1['budget_ok'] and r0['budget_ok']),
                   parity_ok=bool(tm == 32 and cos >= 0.99999 and
                                  (full_tokens is None or full_tokens == 32)),
                   saving_ok=bool(save >= 0.8))
        C.append(OUT, rec); print('[headcmp]', json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
