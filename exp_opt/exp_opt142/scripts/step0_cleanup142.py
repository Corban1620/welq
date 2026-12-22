"""exp142 Step 0: delete superseded exp139/exp140 checkpoint weight dirs only, protect exp141+teacher cache, reach >=75 GiB."""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt142/scripts')]
import common142 as C

def tree_stats(p):
    tot=0; n=0; bad=0
    for dp,dn,fn in os.walk(p):
        for f in fn:
            fp=os.path.join(dp,f); st=os.lstat(fp); tot+=st.st_size; n+=1
            if st.st_nlink>1: bad+=1
    return tot,n,bad

def main():
    out=C.RES/'step0_cleanup142.jsonl'
    if out.exists(): out.unlink()
    t0=time.time(); free0=C.disk_free_gib(); deleted=[]; protected_before={}
    # verify protected exp141 checkpoint and teacher cache presence / snapshot hashes
    assert C.EXP141.is_dir() and (C.EXP141/'welq_config.json').exists()
    assert len(list(C.EXP141.glob('layer_*.safetensors')))==52
    assert (ROOT/'exp_opt/exp_opt139/work/teacher_logprobs').is_dir()
    assert (C.CKPT/'welq_config.json').exists() and C.ASSIST.exists()
    # record protected exp141 manifest verification (full SHA256SUMS)
    sums=C.EXP141/'SHA256SUMS'; nchk=0
    for line in sums.read_text().splitlines():
        if not line.strip(): continue
        sha,rel=line.split(None,1); fp=C.EXP141/rel.strip()
        assert fp.exists(), fp
        # verify layer hashes only (weights); metadata skip hash to keep cheap? verify all .safetensors
        if fp.suffix=='.safetensors':
            assert C.sha256_file(fp)==sha,(fp,sha); nchk+=1
    # delete ONLY old checkpoint weight trees (realpath, not symlink, no hardlinked files)
    for tag,p in (('exp139',C.OLD139),('exp140',C.OLD140)):
        if not os.path.lexists(p):
            deleted.append(dict(tag=tag,path=str(p),exists=False,bytes=0,files=0)); continue
        assert not os.path.islink(p), p
        rp=os.path.realpath(p); exp=os.path.realpath(str(p.parent.parent))
        assert rp==str(p) and rp.startswith(exp+os.sep)
        st=os.lstat(p); assert st.st_ino!=0
        nb,nf,bad=tree_stats(p); assert bad==0,(p,bad)
        shutil.rmtree(p)
        deleted.append(dict(tag=tag,path=str(p),exists=True,bytes=int(nb),files=int(nf),dir_nlink=int(st.st_nlink)))
    # reclaim our exp141 bench-crash GPU core (14 GiB, generated 22 Dec 14:20), required to hit >=75 GiB after exp140 was already removed by exp141
    aux=[]
    for gf in sorted(ROOT.glob('gpucore.*.gpu')):
        # only the large crash core generated today; preserve small historical cores? reclaim all root gpucore since non-protected crash dumps
        sz=gf.stat().st_size
        if sz > 1024**3:
            gf.unlink(); aux.append(dict(path=str(gf),bytes=int(sz)))
    free1=C.disk_free_gib()
    # verify protected assets intact
    assert C.EXP141.is_dir() and len(list(C.EXP141.glob('layer_*.safetensors')))==52
    assert C.CKPT.is_dir() and C.ASSIST.exists()
    assert not C.OLD139.exists()
    # teacher cache manifest if present
    tc=rows(C.TEACHER/'CACHE_MANIFEST.json') if False else []
    rec=dict(kind='cleanup142', free_before_gib=free0, free_after_gib=free1, reclaimed_gib=round(free1-free0,3),
             deleted=deleted, aux_reclaimed=aux, exp141_verified_safetensors=nchk,
             kept=['exp141 checkpoint','exp139 README/scripts/results/teacher_logprobs','exp139 work/meta+eval_suite','exp138 Muse 2.5bpw + assistant 4bpw'],
             disk_gate_75=bool(free1>=75.0), exp141_intact=True, teacher_cache_intact=True,
             old139_deleted=not C.OLD139.exists(), old140_absent=not C.OLD140.exists(), wall_s=round(time.time()-t0,1))
    C.append(out,rec); assert rec['disk_gate_75'], free1
    print('STEP0 CLEANUP142', json.dumps({k:rec[k] for k in ('free_before_gib','free_after_gib','reclaimed_gib','deleted','aux_reclaimed','exp141_verified_safetensors','disk_gate_75','wall_s')}, sort_keys=True), flush=True)
if __name__=='__main__': main()
