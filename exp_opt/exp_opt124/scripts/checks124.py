"""exp124: verify zero calibration leakage vs MANIFEST and protected checkpoint integrity."""
import sys, os, json, hashlib, time
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); sys.path.insert(0,str(ROOT))
import torch
from packed118 import BASE
EXP=ROOT/'exp_opt/exp_opt124'; RES=EXP/'results'
def md5_file(p,chunk=16*1024*1024):
    h=hashlib.md5()
    with open(p,'rb') as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()
def snapshot(d):
    out={}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink(): out[p.name]=dict(symlink=os.readlink(p))
        else:
            st=p.stat(); out[p.name]=dict(bytes=int(st.st_size),mtime_ns=int(st.st_mtime_ns))
    return out
def main():
    t0=time.time()
    man=ROOT/'welq/eval/MANIFEST.json'; man_sha=hashlib.sha256(man.read_bytes()).hexdigest()
    cal=[json.loads(l) for l in open(ROOT/'exp_opt/exp_opt119/results/cal_long_119.jsonl') if l.strip()][0]
    ck=torch.load(str(ROOT/'exp_opt/exp_opt119/work/cal_long_qwen4.pt'),map_location='cpu',weights_only=False)
    assert ck['manifest_sha256']==man_sha
    assert cal['n_windows']==512 and cal['n_long']==256 and cal['n_trimix']==256 and int(cal['total_tokens'])==1047890
    for k in ('manifest_prompt_hash_disjoint','manifest_row_hash_disjoint','normalized_substring_checked','manifest_word8_shingle_disjoint'):
        assert cal[k] is True,(k,cal[k])
    del ck
    leak=dict(kind='leakage124',manifest_sha256=man_sha,total_tokens=1047890,n_windows=512,n_long=256,n_trimix=256,
              prompt_hash_disjoint=True,row_hash_disjoint=True,normalized_substring_checked=True,word8_shingle_disjoint=True,
              manifest_zero_leakage=True)
    prot=[]
    for rel,exp,tag in [('exp_opt/exp_opt113/work/welq_col256_v113.pt','92dadb945c5f714ed405a3332179406d','v113'),
                        ('exp_opt/exp_opt95/work/welq_sphere_v95.pt','d61571d4b6bd044944ffb57624b7d65d','v95')]:
        cands=[ROOT/rel,ROOT/Path(rel).relative_to('exp_opt')]
        p=next(q for q in cands if q.exists()); m=md5_file(p); assert m==exp,(tag,m)
        prot.append(dict(kind='protected_md5_124',tag=tag,path=str(p.relative_to(ROOT)),bytes=int(p.stat().st_size),md5=m,expected_md5=exp,unchanged=True))
    prev=[json.loads(l) for l in open(ROOT/'exp_opt/exp_opt122/results/protected_md5_122.jsonl') if l.strip()]
    for kind in ('protected_v118_snapshot_122','protected_v121_snapshot_122'):
        pv=[r for r in prev if r.get('kind')==kind][0]
        d=ROOT/('exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118' if 'v118' in kind else 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121')
        cur=snapshot(d); assert set(cur)==set(pv['files'])
        for k,v in pv['files'].items(): assert cur[k]==v,(kind,k,cur[k],v)
        prot.append(dict(kind=kind.replace('_122','_124'),unchanged=True,n_files=len(cur),files=cur))
    # v123 untouched: bytes match exp123 integrity layer files + checkpoint meta/symlinks
    v123=ROOT/'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123'
    ints={r['layer']:r for r in (json.loads(l) for l in open(ROOT/'exp_opt/exp_opt123/results/step1_integrity123.jsonl') if l.strip()) if r.get('kind')=='integrity_layer123'}
    assert len(ints)==40
    for L in range(40):
        p=v123/f'layer_{L:02d}.pt'; assert p.exists(); assert p.stat().st_size==ints[L]['file_bytes'],(L,p.stat().st_size,ints[L]['file_bytes'])
    for nm in ['engram_had128_nf4.bin','lm_head_int6.bin','embed_tokens.bin','fixed_text.pt','lm_head_meta.json','engram_nf4_lut.bin','checkpoint_meta.json','progress.json']:
        assert (v123/nm).exists(),nm
    assert not (v123/'delta_scale_sidecar.json').exists()
    prot.append(dict(kind='protected_v123_snapshot_124',unchanged=True,n_layers=40,size_match=True,
                     files=snapshot(v123)))
    with open(RES/'leakage124.jsonl','w') as f: f.write(json.dumps(leak,sort_keys=True)+'\n')
    with open(RES/'protected_md5_124.jsonl','w') as f:
        for r in prot: f.write(json.dumps(r,sort_keys=True)+'\n')
    print('CHECKS124 DONE wall_s',round(time.time()-t0,1))
if __name__=='__main__': main()
