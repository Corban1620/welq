"""exp89 Step2.4: reload welq_sphere_v89.pt fresh, strict-unpack 252 Sphere8, repack-equality + RMS asserts, write model_v89 (template v88, rewrite q/k/o/down tensors)."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import get_w, SRC, DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results')
V88=Path('../exp_opt88/work/model_v88'); M89=WORK/'model_v89'
def rms_rel(W,Whf): return float(((W.float()-Whf.float())**2).mean().sqrt()/Whf.float().square().mean().sqrt())
def main():
    t00=time.time()
    ckpt=torch.load(str(WORK/'welq_sphere_v89.pt'),weights_only=False,map_location='cpu')
    mats=ckpt['matrices']; assert len(mats)==252
    coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    exp_rms={}
    for r in [json.loads(l) for l in open(RES/'quant89.jsonl')]: exp_rms[r['key']]=r['rms']
    for r in [json.loads(l) for l in open(RES/'reuse89.jsonl')]: exp_rms[r['key']]=r['rms']
    assert len(exp_rms)==252, len(exp_rms)
    if M89.exists(): shutil.rmtree(M89)
    shutil.copytree(V88,M89,copy_function=os.link)
    wm=json.load(open(M89/'model.safetensors.index.json'))['weight_map']
    by={}; lf=open(RES/'assembly89.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'assembly89.jsonl')} if (RES/'assembly89.jsonl').exists() else set()
    n=0
    for key in sorted(mats.keys()):
        e=mats[key]; Whf=get_w(SRC,key).float(); M,N=Whf.shape
        pu=e['packed_u64']
        assert tuple(pu.shape)==(M,N//64,2), (key,tuple(pu.shape),(M,N))
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw2,k2=unpack8_79(hi,lo,tab32)
        V=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
        hi2,lo2=pack8_79(rw2.reshape(-1,8).tolist(),k2.reshape(-1,8).tolist(),tab32)
        repack_eq=bool((hi2==hi).all() and (lo2==lo).all()); assert repack_eq, key
        Dc=torch.ones(N,device=DEV)
        W=decode_U85(V.float(),e['su'].float().to(DEV),e['sv'].float().to(DEV),Dc,signs(N),signs(M),4096,128)
        Wb=W.to(torch.bfloat16).cpu()
        r_=rms_rel(Wb.float(),Whf); x_=exp_rms[key]
        rec=dict(key=key,shape=[M,N],rms_assembly=r_,rms_jsonl=x_,rms_dev=abs(r_-x_),repack_equal=repack_eq,shape_ok=True)
        assert abs(r_-x_)<1e-4, (key,r_,x_)
        if key not in done: lf.write(json.dumps(rec)+'\n'); lf.flush()
        n+=1
        if key.endswith(('q_proj','k_proj','o_proj','down_proj')):
            by.setdefault(wm[key+'.weight'],[]).append((key,Wb))
        del V,W,Wb,Whf; gc.collect(); torch.cuda.empty_cache()
        if n%36==0: print('assembled',n,'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); assert n==252
    for shard,items in sorted(by.items()):
        sp=M89/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        assert r0.returncode==0, (shard,r0.stderr[-300:])
        os.replace(dst,sp)
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base=8+hlen
        with open(sp,'r+b') as fh:
            for k,Wt in items:
                fh.seek(base+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        print('wrote shard',shard,len(items),'%.0fs'%(time.time()-t00),flush=True)
        del items; gc.collect()
    print('ASSEMBLE89 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
