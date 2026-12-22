"""exp141 Step 0c: strict disk pre-flight (>=82 GiB free before BF16 pull).

Keeps retained exp139 checkpoint (3/3 NIAH) until exp141 passes; removes non-protected exp140
checkpoint (failed NIAH 2/3) after Step0 isolation/cal512 are complete.
"""
from __future__ import annotations
import os, sys, json, time, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import common141 as C

def rows(p): return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
def one(p, kind):
    rr=[r for r in rows(p) if r.get('kind')==kind]; assert rr,(p,kind); return rr[-1]

def main():
    out = C.RES / 'step0_disk_preflight141.jsonl'
    if out.exists(): out.unlink()
    iso = one(C.RES / 'step0_niah_isolation141.jsonl', 'niah_isolation_summary141')
    cal = one(C.RES / 'step0_cal_sc512_141.jsonl', 'cal_sc512_nemotron141')
    assert cal['zero_leakage'] and cal['onpolicy_fraction'] >= 0.85
    assert C.OLD139.exists()
    free0 = C.disk_free_gib(); deleted = []
    # delete exp140 checkpoint (failed NIAH 2/3); keep exp139 (passed 3/3) until exp141 passes
    targets = [C.OLD140]
    if iso.get('pass_count') == 3:
        for p in targets:
            if p.exists():
                nb = sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink())
                shutil.rmtree(p); deleted.append(dict(path=str(p), bytes=int(nb)))
    free1 = C.disk_free_gib()
    rec = dict(kind='disk_preflight141', free_before_gib=free0, free_after_gib=free1,
               reclaimed_gib=round(free1-free0,3), gate_gib=82.0, pass_free=bool(free1 >= 82.0),
               deleted=deleted, retained_ckpt=str(C.OLD139),
               isolation_pass_count=int(iso.get('pass_count',0)), cal_tokens=int(cal['total_tokens']))
    C.append(out, rec); print('DISK_PREFLIGHT141', json.dumps(rec), flush=True)
    assert free1 >= 82.0, free1

if __name__ == '__main__': main()
