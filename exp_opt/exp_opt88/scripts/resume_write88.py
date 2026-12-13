"""exp88 recovery: unpack ONLY 108 Sphere8 modules from welq_sphere_v88.pt, reflink-copy affected shards, write tensors in place."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder, dp_tables79, unpack8_79, sigma3
from pathlib import Path
WORK=Path('../exp_opt88/work'); RES=Path('../exp_opt88/results')
V83=Path('../exp_opt83/work/model_v83'); M88=WORK/'model_v88'
def main():
    t00=time.time()
    ckpt=torch.load(str(WORK/'welq_sphere_v88.pt'),weights_only=False,map_location='cpu')
    mats=ckpt['matrices']
    coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    if M88.exists(): shutil.rmtree(M88)
    shutil.copytree(V83,M88,copy_function=os.link)
    wm=json.load(open(M88/'model.safetensors.index.json'))['weight_map']
    by={}; n=0
    for key in sorted(mats.keys()):
        e=mats[key]
        if e['mode']!='sphere8': continue
        pu=e['packed_u64']; M,N=pu.shape[0],pu.shape[1]*64
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw2,k2=unpack8_79(hi,lo,tab32)
        V=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
        Dc=torch.ones(N,device=DEV)
        W=decode_U85(V.float(),e['su'].float().to(DEV),e['sv'].float().to(DEV),Dc,signs(N),signs(M),int(e['blk']),int(e.get('blk_out',128)))
        Wb=W.to(torch.bfloat16).cpu()
        by.setdefault(wm[key+'.weight'],[]).append((key,Wb))
        n+=1; del V,W,Wb; gc.collect()
        if n%36==0: print('unpacked sphere8',n,'%.0fs'%(time.time()-t00),flush=True)
    assert n==108, n
    for shard,items in sorted(by.items()):
        sp=M88/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        assert r0.returncode==0, (shard,r0.stderr[-300:])
        os.replace(dst,sp)
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base=8+hlen
        with open(sp,'r+b') as fh:
            for k,Wt in items:
                fh.seek(base+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        print('wrote shard',shard,'tensors',len(items),'%.0fs'%(time.time()-t00),flush=True)
        del items; gc.collect()
    print('RESUME_WRITE88 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
