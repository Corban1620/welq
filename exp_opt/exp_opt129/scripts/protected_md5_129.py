"""exp129 protected asset audit: MD5 v113/v95 and file snapshots of v127/v128/v125/v121/v118/v123."""
import os, json, hashlib, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES=ROOT/'exp_opt/exp_opt129/results'; RES.mkdir(parents=True,exist_ok=True)
BASE=RES/'protected_baseline129.jsonl'
V113_MD5='92dadb945c5f714ed405a3332179406d'; V95_MD5='d61571d4b6bd044944ffb57624b7d65d'

def md5_file(p, chunk=32*1024*1024):
    h=hashlib.md5()
    with open(p,'rb') as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def files_snapshot(d):
    out={}
    for p in sorted(Path(d).iterdir()):
        if p.is_symlink():
            out[p.name]=dict(symlink=os.readlink(p))
        else:
            st=p.stat(); out[p.name]=dict(bytes=int(st.st_size),mtime_ns=int(st.st_mtime_ns))
    return out

CKPTS=[('v127','exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'),
       ('v128','exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'),
       ('v125','exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'),
       ('v121','exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'),
       ('v118','exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'),
       ('v123','exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123')]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--save-baseline',action='store_true')
    ap.add_argument('--out',default=str(RES/'protected_md5_129.jsonl'))
    args=ap.parse_args()
    rows=[]
    for tag,rel,expected in [('v113','exp_opt/exp_opt113/work/welq_col256_v113.pt',V113_MD5),
                             ('v95','exp_opt/exp_opt95/work/welq_sphere_v95.pt',V95_MD5)]:
        p=ROOT/rel; assert p.exists(),p
        m=md5_file(p); assert m==expected,(tag,m,expected)
        rows.append(dict(kind='protected_md5_129',tag=tag,path=rel,bytes=int(p.stat().st_size),
                         md5=m,expected_md5=expected,unchanged=True))
        print('MD5',tag,m,flush=True)
    if args.save_baseline:
        rows=[]
        for tag,rel,_ in [('v113','exp_opt/exp_opt113/work/welq_col256_v113.pt',None),
                          ('v95','exp_opt/exp_opt95/work/welq_sphere_v95.pt',None)]:
            p=ROOT/rel
            m=md5_file(p)
            rows.append(dict(kind='protected_baseline129_md5',tag=tag,path=rel,bytes=int(p.stat().st_size),md5=m))
        for tag,rel in CKPTS:
            d=ROOT/rel; cur=files_snapshot(d)
            rows.append(dict(kind='protected_baseline129_snapshot',tag=tag,path=rel,n_files=len(cur),
                             total_bytes=int(sum(v.get('bytes',0) for v in cur.values())),files=cur))
            print('SNAP',tag,len(cur),flush=True)
        with open(BASE,'w') as f:
            for r in rows: f.write(json.dumps(r,sort_keys=True)+'\n')
        print('SAVED BASELINE',BASE,flush=True); return
    base=[json.loads(l) for l in open(BASE) if l.strip()]
    bmd={r['tag']:r for r in base if r.get('kind')=='protected_baseline129_md5'}
    for tag in ('v113','v95'):
        p=ROOT/next(x['path'] for x in base if x.get('kind')=='protected_baseline129_md5' and x['tag']==tag)
        m=md5_file(p); assert m==bmd[tag]['md5'],(tag,m,bmd[tag]['md5'])
    for tag,rel in CKPTS:
        pv=next(r for r in base if r.get('kind')=='protected_baseline129_snapshot' and r['tag']==tag)
        cur=files_snapshot(ROOT/rel)
        assert len(cur)==int(pv['n_files']),(tag,len(cur),pv['n_files'])
        assert set(cur)==set(pv['files']),(tag,set(cur)^set(pv['files']))
        for k,v in pv['files'].items():
            assert cur[k]==v,(tag,k,cur[k],v)
        rows.append(dict(kind='protected_snapshot_129',tag=tag,n_files=len(cur),
                         total_bytes=int(sum(v.get('bytes',0) for v in cur.values())),unchanged=True))
        print('SNAPSHOT',tag,len(cur),'unchanged',flush=True)
    with open(args.out,'w') as f:
        for r in rows: f.write(json.dumps(r,sort_keys=True)+'\n')
    print('PROTECTED129 DONE',flush=True)

if __name__=='__main__': main()
