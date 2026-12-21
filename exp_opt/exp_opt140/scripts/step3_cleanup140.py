"""exp140: delete exp140 build scratch; delete superseded exp139 checkpoint ONLY if exp140 passes every gate."""
from __future__ import annotations
import os, sys, json, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import common140 as C


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(p, kind):
    rr = [r for r in rows(p) if r.get('kind') == kind]
    assert rr, (p, kind)
    return rr[-1]


def main():
    out = C.RES / 'step3_cleanup140.jsonl'
    if out.exists(): out.unlink()
    q140 = one(C.RES / 'step2_eval_welq140.jsonl', 'eval_model140')
    q139 = one(C.EXP139 / 'results' / 'step2_eval_welq139.jsonl', 'eval_model139')
    qs = one(C.EXP139 / 'results' / 'step2_eval_honksc139.jsonl', 'eval_model139')
    o = q140['overall']; o139 = q139['overall']; os_ = qs['overall']
    beats139 = bool(o['mean_kl'] < o139['mean_kl'] and o['median_kl'] < o139['median_kl'] and
                    o['top1_agreement_pct'] > o139['top1_agreement_pct'])
    beats_sc = bool(o['mean_kl'] < os_['mean_kl'] and o['median_kl'] < os_['median_kl'] and
                    o['top1_agreement_pct'] > os_['top1_agreement_pct'])
    assert beats139, 'exp140 must strictly beat exp139 for cleanup'
    da = {d['domain']: d['kl_nats_per_token'] for d in q140['per_domain']}
    ds = {d['domain']: d['kl_nats_per_token'] for d in qs['per_domain']}
    win_s = sum(int(da[k] < ds[k]) for k in da)
    q_pass = bool(beats_sc and win_s >= 8)
    fin = one(C.RES / 'step1_finalize140.jsonl', 'finalize140'); assert fin['pass_all']
    par = one(C.RES / 'step3_engine_parity140.jsonl', 'engine_parity_summary140'); assert par['pass_all']
    pyt = one(C.RES / 'step3_pytest140.jsonl', 'pytest_summary140'); assert pyt['pass_all']
    aud = one(C.RES / 'step3_kernel_audit140.jsonl', 'resource_global_summary140'); assert aud['zero_spills_priv']
    prot = one(C.RES / 'step3_protected_md5_140.jsonl', 'protected_summary140'); assert prot['all_unchanged']
    niah = one(C.RES / 'step3_niah140.jsonl', 'niah_summary140'); assert niah['peak_vram_gib'] <= 14.5 and niah['kv_dtype'] == 'int4'
    srv = one(C.RES / 'step3_server140.jsonl', 'server140'); assert srv['pass_ttft'] and srv['ttft_warm_s'] <= 0.35
    bench = rows(C.RES / 'step3_engine_bench140.jsonl')
    k0 = {int(r['ctx']): r for r in bench if r.get('kind') == 'speed_k0_140'}
    pf = {int(r['tokens']): r for r in bench if r.get('kind') == 'speed_prefill_140'}
    assert k0[128]['tok_s'] >= 125 and k0[2048]['tok_s'] >= 120 and k0[8192]['tok_s'] >= 118
    assert pf[2048]['tok_s'] >= 1800 and pf[8192]['tok_s'] >= 2200
    delete_old = bool(q_pass)
    targets = [C.WORK / 'streams140', C.WORK / 'hidden139_final.pt', C.WORK / 'heads140',
               C.WORK / 'extbuild_viterbi140_ilp', C.WORK / 'viterbi_col256.hip.bak']
    if delete_old:
        targets += [C.OLD_CKPT, C.EXP139 / 'work' / 'mini_ckpt139']
    free0 = C.disk_free_gib()
    deleted = []
    for p in targets:
        if p.is_dir():
            nb = sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink())
            nf = sum(1 for f in p.rglob('*') if f.is_file())
            shutil.rmtree(p)
            deleted.append(dict(path=str(p), kind='tree', bytes=int(nb), files=int(nf)))
        elif p.exists():
            nb = p.stat().st_size; p.unlink()
            deleted.append(dict(path=str(p), kind='file', bytes=int(nb), files=1))
    free1 = C.disk_free_gib()
    rec = dict(kind='cleanup140', free_before_gib=free0, free_after_gib=free1,
               reclaimed_gib=round(free1 - free0, 3), deleted=deleted,
               exp140_beats_exp139=beats139, quality_gate_pass=q_pass,
               niah_pass=bool(niah['pass_all']), niah_pass_count=int(niah['pass_count']),
               old_ckpt_deleted=delete_old,
               old_ckpt_retained_reason=('all gates passed' if delete_old else
                                         'quality gate MISS vs SC H5; exp139 checkpoint retained per retention rule'),
               note='exp140 scratch deleted; superseded exp139 checkpoint deleted only if exp140 passes every gate',
               gate_free_65=bool(free1 >= 65.0), pass_free=bool(free1 >= 65.0))
    C.append(out, rec)
    print('CLEANUP140', json.dumps({k: rec[k] for k in ('free_before_gib', 'free_after_gib', 'reclaimed_gib', 'quality_gate_pass', 'old_ckpt_deleted', 'pass_free')}), flush=True)
    assert free1 >= 65.0, free1


if __name__ == '__main__':
    main()
