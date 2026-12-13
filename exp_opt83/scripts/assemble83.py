"""exp83: reload welq_sphere_v83.pt fresh from disk, unpack all 252, assemble model_v83, integrity asserts."""
import sys,os,json,math,time,gc,torch,shutil
sys.path[:0]=['../exp_opt83/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import get_w, SRC, DEV
from packed76 import decode_U76
from packed75 import signs
from sphere79 import LeaderCoder
from sphere80 import build_k17sub, pack4_80, unpack4_80
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt83/work'); RES=Path('../exp_opt83/results'); OUT=Path('../exp_opt83/work/model_v83')
def rms_rel(W,Whf): return float(((W.float()-Whf.float())**2).mean().sqrt()/Whf.float().square().mean().sqrt())
def main():
    t00=time.time()
    pk=torch.load(str(WORK/'welq_sphere_v83.pt'),weights_only=False)
    coder=LeaderCoder(17); sub=build_k17sub()
    # verify leader table matches stored
    leaders_stored=pk['leaders_int8'].numpy()
    leaders_cat=np.concatenate([coder.leaders[k] for k in range(18)],axis=0)
    assert (leaders_stored==leaders_cat.astype(np.int8)).all(), 'leader table mismatch'
    recs={json.loads(l)['key']:json.loads(l) for l in open(RES/'metrics83.jsonl')}
    assert len(pk['matrices'])==252 and len(recs)==252
    OUT.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,OUT/p.name)
    max_rms_diff=0.0; max_parity=0.0
    for shardp in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shardp),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}
        for key in list(data.keys()):
            if not key.endswith('.weight'): continue
            mk=key[:-7]
            if mk not in pk['matrices']: continue
            d=pk['matrices'][mk]
            u=d['u64'].numpy().view(np.uint64).reshape(-1)
            rw2,k2=unpack4_80(u,sub['tab'],sub)
            # re-pack check (bit-exact roundtrip of packed representation)
            u2=pack4_80(rw2,k2,sub)
            assert (u2==u).all(), f'{mk}: re-pack mismatch'
            M,N=data[key].shape
            Vrec=coder.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)
            W=decode_U76(torch.from_numpy(Vrec).to(DEV),d['su'].float().to(DEV),d['sv'].float().to(DEV),
                         torch.ones(N,device=DEV) if d.get('Dc') is None else d['Dc'].float().to(DEV),
                         signs(N),signs(M),d['blk']).cpu()
            Wbf=W.to(torch.bfloat16)
            assert tuple(Wbf.shape)==tuple(data[key].shape), (mk,Wbf.shape,data[key].shape)
            # integrity: RMS vs jsonl (bf16)
            r_=rms_rel(Wbf.float(),data[key].float())
            diff=abs(r_-recs[mk]['rms_full']); max_rms_diff=max(max_rms_diff,diff)
            assert diff<1e-5, f'{mk}: RMS diff {diff}'
            max_parity=max(max_parity,recs[mk]['parity'])
            data[key]=Wbf.contiguous()
        tmp=str(OUT/shardp.name)+'.tmp'; save_file(data,tmp,metadata={'format':'pt'}); os.replace(tmp,OUT/shardp.name)
        del data; gc.collect()
        print('assembled',shardp.name,'%.0fs'%(time.time()-t00),flush=True)
    assert max_parity<=1e-3, max_parity
    print('ASSEMBLE83 DONE max_rms_diff',max_rms_diff,'max_parity_jsonl',max_parity,'sec',round(time.time()-t00,1),flush=True)
    json.dump(dict(max_rms_diff=max_rms_diff,max_parity=max_parity,sec=round(time.time()-t00,1)),open(RES/'assembly83.json','w'),indent=2)
if __name__=='__main__': main()
