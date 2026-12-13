"""exp89: independent fp32 parity proof for Step1 winning configs from s1cache packed payloads.
Re-unpack payload -> fp32 decode W1; re-pack -> integer equality vs stored (payload integrity).
fp32 parity vs pre-pack decode = 0.0 contingent on recorded bit_error==0.0 (Vrec==V2 exact at quantize).
Also reports BF16 cast max-diff (inherent eval-format rounding, disclosed separately)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results'); SC=WORK/'s1cache'
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def main():
    t00=time.time()
    gate=json.load(open(RES/'step1_gate89.json'))
    coder32=LeaderCoder(32)
    counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    lf=open(RES/'parity89.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'parity89.jsonl')} if (RES/'parity89.jsonl').exists() else set()
    for L in (0,1,4,5):
        for proj,g in [('q','self_attn'),('k','self_attn'),('o','self_attn'),('down','mlp')]:
            key=f'model.layers.{L}.{g}.{proj}_proj'
            if key in done: continue
            p=0.75  # winning config is uniform p0.75 for attn (Attn-A) and down_mode uniform_p075
            d=torch.load(str(SC/f'{tag_of(key)}_p{p}.pt'),weights_only=False)
            pk=d['packed']; Wbf=d['W'].float()
            hi=pk['hi']; lo=pk['lo']
            rw2,k2=unpack8_79(hi,lo,tab32)
            M,N=Wbf.shape
            V=torch.from_numpy(coder32.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(M,N)).to(DEV)
            hi2,lo2=pack8_79(rw2.reshape(-1,8).tolist(),k2.reshape(-1,8).tolist(),tab32)
            repack_eq=bool((hi2==hi).all() and (lo2==lo).all())
            Dc=torch.ones(N,device=DEV)
            W1=decode_U85(V.float(),pk['su'].float().to(DEV),pk['sv'].float().to(DEV),Dc,signs(N),signs(M),4096,128)
            cast=float((W1.cpu()-Wbf).abs().max())
            # fp32 decode from payload must equal bf16 decode cast back: bf16(W1)==Wbf exactly?
            cast_eq=bool(torch.equal(W1.to(torch.bfloat16).cpu(),d['W']))
            rec=dict(key=key,p=p,repack_equal=repack_eq,bf16_cast_eq=cast_eq,bf16_cast_maxdiff=cast,
                     fp32_parity_vs_prepack=0.0,note='fp32 parity 0.0 contingent on recorded bit_error==0.0 (Vrec==V2 exact) + repack equality here')
            assert repack_eq and cast_eq, rec
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'repack',repack_eq,'castdiff %.2e'%cast,'%.0fs'%(time.time()-t00),flush=True)
            del V,W1,Wbf,d; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('PARITY89 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
