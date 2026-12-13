"""exp88 Step2.3: reload welq_sphere_v88.pt fresh from disk, strict-unpack all 252, write model_v88 (reflink+in-place), integrity asserts -> results/assembly88.jsonl."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import get_w, SRC, DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from sphere80 import build_k17sub, pack4_80, unpack4_80
from pathlib import Path
WORK=Path('../exp_opt88/work'); RES=Path('../exp_opt88/results')
V83=Path('../exp_opt83/work/model_v83'); M88=WORK/'model_v88'
def rms_rel(W,Whf): return float(((W.float()-Whf.float())**2).mean().sqrt()/Whf.float().square().mean().sqrt())
def main():
    t00=time.time()
    ckpt=torch.load(str(WORK/'welq_sphere_v88.pt'),weights_only=False,map_location='cpu')
    mats=ckpt['matrices']; assert len(mats)==252
    sub=build_k17sub()
    coder17=LeaderCoder(17); coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    # expected RMS: quant88 (72 gate/up) + v88_layers V_win rows (36 v) + metrics83 rms_full (144 reused)
    exp_rms={}
    for r in [json.loads(l) for l in open(RES/'quant88.jsonl')]: exp_rms[r['key']]=r['rms']
    gate=json.load(open(RES/'step1_gate88.json')); pmap={int(k):v for k,v in [r for r in [json.loads(l) for l in open(RES/'v88.jsonl')] if r['job']==gate['V_win']][0]['pmap'].items()}
    for r in [json.loads(l) for l in open(RES/'v88_layers.jsonl')]:
        if pmap.get(r['layer'])==r['p']: exp_rms[r['key']]=r['rms']
    for r in [json.loads(l) for l in open('../exp_opt83/results/metrics83.jsonl')]:
        exp_rms.setdefault(r['key'],r['rms_full'])
    assert len(exp_rms)>=252, len(exp_rms)
    if M88.exists(): shutil.rmtree(M88)
    shutil.copytree(V83,M88,copy_function=os.link)
    wm=json.load(open(M88/'model.safetensors.index.json'))['weight_map']
    by={}
    lf=open(RES/'assembly88.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'assembly88.jsonl')} if (RES/'assembly88.jsonl').exists() else set()
    n_ok=0
    for key in sorted(mats.keys()):
        e=mats[key]; Whf=get_w(SRC,key).float(); M,N=Whf.shape
        if e['mode']=='sphere4':
            u=e['u64'].numpy().astype(np.uint64).reshape(-1)
            rw2,k2=unpack4_80(u,sub['tab'],sub)
            V=torch.from_numpy(coder17.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            # idempotent re-pack equality (strict payload integrity)
            u2=pack4_80(rw2.reshape(-1,4),k2.reshape(-1,4),sub)
            assert (u2==u).all(), f'{key} sphere4 repack mismatch'
            Dc=torch.ones(N,device=DEV)
            W=decode_U85(V.float(),e['su'].float().to(DEV),e['sv'].float().to(DEV),Dc,signs(N),signs(M),int(e['blk']),128)
        else:
            pu=e['packed_u64']
            hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
            rw2,k2=unpack8_79(hi,lo,tab32)
            V=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            hi2,lo2=pack8_79(rw2.reshape(-1,8).tolist(),k2.reshape(-1,8).tolist(),tab32)
            assert (hi2==hi).all() and (lo2==lo).all(), f'{key} sphere8 repack mismatch'
            Dc=torch.ones(N,device=DEV)
            W=decode_U85(V.float(),e['su'].float().to(DEV),e['sv'].float().to(DEV),Dc,signs(N),signs(M),int(e['blk']),int(e.get('blk_out',128)))
        Wb=W.to(torch.bfloat16).cpu()
        assert tuple(Wb.shape)==(M,N), (key,tuple(Wb.shape),(M,N))
        r_=rms_rel(Wb.float(),Whf); x_=exp_rms[key]
        biterr=None  # recorded at quantize time in quant88/v88_layers/metrics83 (0.0); assembly proves payload identity via repack+RMS
        rec=dict(key=key,mode=e['mode'],shape=[M,N],rms_assembly=r_,rms_jsonl=x_,rms_dev=abs(r_-x_),
                 repack_equal=True,shape_ok=True)
        tol=6e-5 if e['mode']=='sphere8' else 1e-5  # sphere8 jsonl rms stored rounded 4dp (max err 5e-5); sphere4 rms_full full precision
        assert abs(r_-x_)<tol, (key,r_,x_)
        if key not in done: lf.write(json.dumps(rec)+'\n'); lf.flush()
        n_ok+=1
        if e['mode']=='sphere8':  # only changed tensors need shard writes (others byte-identical via hardlink copy)
            by.setdefault(wm[key+'.weight'],[]).append((key,Wb))
        del V,W,Wb,Whf; gc.collect()
        if n_ok%36==0: print('assembled',n_ok,'%.0fs'%(time.time()-t00),flush=True)
    lf.close()
    for shard,items in by.items():
        sp=M88/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        if r0.returncode!=0: shutil.copyfile(str(sp),dst)
        os.replace(dst,sp)
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base=8+hlen
        with open(sp,'r+b') as fh:
            for k,Wt in items:
                fh.seek(base+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        del items; gc.collect()
    print('ASSEMBLE88 DONE ok=',n_ok,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
