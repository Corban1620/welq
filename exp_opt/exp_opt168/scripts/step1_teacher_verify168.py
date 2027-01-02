"""exp168: verify teacher cache completeness/shape/sanity before source purge."""
from __future__ import annotations
import os, sys, json, time, math
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import common168 as C

def main():
    recs = [json.loads(l) for l in open(C.EVAL / 'eval_sage_a15_11domain.jsonl') if l.strip()]
    V = C.VOCAB; tot_eval = 0; missing = []
    for r in recs:
        p = C.TEACHER / 'eval' / (r['id'] + '.npy')
        if not p.exists(): missing.append(r['id']); continue
        n = len(r['tpos'])
        mm = np.load(str(p), mmap_mode='r')
        assert tuple(mm.shape) == (n, V), (r['id'], mm.shape, (n, V))
        del mm
        tot_eval += 1
    assert not missing and tot_eval == len(recs) == 160, (len(missing), tot_eval)
    wp = C.TEACHER / 'wt2_logprobs.f16.npy'
    assert wp.exists() and wp.stat().st_size >= 32 * 2047 * V * 2
    for g in ('guard_chat_tr', 'guard_chat_va', 'guard_prose_tr', 'guard_prose_va'):
        p = C.TEACHER / 'guards' / f'{g}.f16.npy'
        assert p.exists(), g
        assert (C.TEACHER / 'guards' / f'{g}.top1.npy').exists()
    H = np.load(str(C.TEACHER / 'H_head.npy'))
    assert H.shape == (C.HIDDEN, C.HIDDEN) and np.isfinite(H).all() and float(np.trace(H)) > 0
    ch = np.load(str(C.TEACHER / 'cal_hidden_final.npy'), mmap_mode='r')
    assert tuple(ch.shape) == (C.H_WINDOWS, C.WINDOW_LEN, C.HIDDEN), ch.shape
    # spot check probabilities/logprobs for 3 rows each of two convs
    import torch
    for r in (recs[0], recs[100]):
        a = np.load(str(C.TEACHER / 'eval' / (r['id'] + '.npy')), mmap_mode='r')
        assert tuple(a.shape) == (len(r['tpos']), V)
        rows = np.asarray(a[:5], dtype=np.float32)
        assert np.isfinite(rows).all()
        mass = np.exp(rows).sum(-1)
        assert ((mass > 0.99) & (mass < 1.01)).all(), mass
    # wt2 spot check
    wt = np.lib.format.open_memmap(str(wp), mode='r', dtype=np.float16, shape=(32, 2047, V))
    rows = np.asarray(wt[0, :4], dtype=np.float32)
    assert np.isfinite(rows).all()
    mass = np.exp(rows).sum(-1); assert ((mass > 0.99) & (mass < 1.01)).all(), mass
    rec = dict(kind='teacher_verify168', eval_convs=tot_eval,
               eval_tokens=sum(len(r['tpos']) for r in recs),
               eval_bytes=sum((C.TEACHER / 'eval' / (r['id'] + '.npy')).stat().st_size for r in recs),
               wt2_bytes=int(wp.stat().st_size), H_sha256=C.sha256_file(C.TEACHER / 'H_head.npy'),
               cal_hidden_shape=list(ch.shape), disk_free_gib=C.disk_free_gib())
    C.append(C.RES / 'step1_teacher_verify168.jsonl', rec)
    print('TEACHER_VERIFY168 OK', json.dumps(rec, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
