"""exp141: delete superseded exp139/exp140 checkpoints + scratch ONLY after ALL gates pass (free >=80 GiB)."""
from __future__ import annotations
import os, sys, json, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import common141 as C

def rows(p): return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
def one(p, kind):
    rr=[r for r in rows(p) if r.get('kind')==kind]; assert rr,(p,kind); return rr[-1]

def main():
    out = C.RES / 'step3_cleanup141.jsonl'
    if out.exists(): out.unlink()
    q = one(C.RES / 'step2_eval_welq141.jsonl', 'eval_model141')
    qs = one(C.EXP139 / 'results' / 'step2_eval_honksc139.jsonl', 'eval_model139')
    qh = one(C.EXP139 / 'results' / 'step2_eval_honk139.jsonl', 'eval_model139')
    o = q['overall']; os_ = qs['overall']; oh = qh['overall']
    da = {d['domain']: d['kl_nats_per_token'] for d in q['per_domain']}
    ds = {d['domain']: d['kl_nats_per_token'] for d in qs['per_domain']}
    dh = {d['domain']: d['kl_nats_per_token'] for d in qh['per_domain']}
    win_s = sum(int(da[k] < ds[k]) for k in da); win_h = sum(int(da[k] < dh[k]) for k in da)
    def beats(a,b): return a['mean_kl']<b['mean_kl'] and a['median_kl']<b['median_kl'] and a['top1_agreement_pct']>b['top1_agreement_pct']
    q_pass = bool(beats(o, oh) and beats(o, os_) and win_h == 11 and win_s >= 8)
    assert q_pass, 'quality dominance gate not passed; refusing cleanup'
    fin = one(C.RES / 'step1_finalize141.jsonl', 'finalize141'); assert fin['pass_all']
    par = one(C.RES / 'step3_engine_parity141.jsonl', 'engine_parity_summary141'); assert par['pass_all'] and par['match_total']==128
    pyt = one(C.RES / 'step3_pytest141.jsonl', 'pytest_summary141'); assert pyt['pass_all']
    aud = one(C.RES / 'step3_kernel_audit141.jsonl', 'resource_global_summary141'); assert aud['zero_spills_priv']
    prot = one(C.RES / 'step3_protected_md5_141.jsonl', 'protected_summary141'); assert prot['all_unchanged']
    niah = one(C.RES / 'step3_niah141.jsonl', 'niah_summary141'); assert niah['pass_all'] and niah['pass_count']==3
    srv = one(C.RES / 'step3_server141.jsonl', 'server141'); assert srv['pass_ttft'] and srv['ttft_warm_s']<=0.30
    bench = rows(C.RES / 'step3_engine_bench141.jsonl')
    k0 = {int(r['ctx']): r for r in bench if r.get('kind')=='speed_k0_141'}
    pf = {int(r['tokens']): r for r in bench if r.get('kind')=='speed_prefill_141'}
    assert k0[128]['tok_s']>=125 and k0[2048]['tok_s']>=120 and k0[8192]['tok_s']>=118
    assert max(k0[c]['peak_reserved_gib'] for c in k0) <= 13.0
    assert pf[2048]['tok_s']>=2100 and pf[8192]['tok_s']>=3000
    free0 = C.disk_free_gib(); deleted=[]
    targets = [C.OLD139, C.OLD140, C.EXP139 / 'work' / 'mini_ckpt139',
               C.WORK / 'streams141', C.WORK / 'heads141']
    for p in targets:
        if p.is_dir():
            nb=sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink())
            nf=sum(1 for f in p.rglob('*') if f.is_file())
            shutil.rmtree(p); deleted.append(dict(path=str(p), kind='tree', bytes=int(nb), files=int(nf)))
        elif p.exists():
            nb=p.stat().st_size; p.unlink(); deleted.append(dict(path=str(p), kind='file', bytes=int(nb), files=1))
    free1 = C.disk_free_gib()
    rec = dict(kind='cleanup141', free_before_gib=free0, free_after_gib=free1,
               reclaimed_gib=round(free1-free0,3), deleted=deleted,
               old_ckpts_deleted=True, quality_gate_pass=q_pass, niah_pass=bool(niah['pass_all']),
               note='superseded exp139/exp140 checkpoints deleted after exp141 passed all gates',
               gate_free_80=bool(free1>=80.0), pass_free=bool(free1>=80.0))
    C.append(out, rec)
    print('CLEANUP141', json.dumps({k: rec[k] for k in ('free_before_gib','free_after_gib','reclaimed_gib','old_ckpts_deleted','pass_free')}), flush=True)
    assert free1 >= 80.0, free1

if __name__ == '__main__': main()
