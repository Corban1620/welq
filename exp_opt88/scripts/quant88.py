"""exp88 Step2: quantize 72 gate/up Sphere8 blk4096 cal256 p0.75 R0(step2 rlim), strict pack cache per module."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from quant_core88 import quantize_sphere8, bal_H
from pathlib import Path
WORK=Path('../exp_opt88/work'); RES=Path('../exp_opt88/results'); PK=WORK/'packed88'
def main():
    t00=time.time(); PK.mkdir(parents=True,exist_ok=True)
    calmlp=torch.load('../exp_opt87/work/grams87_cal256_mlp.pt',weights_only=False)
    lf=open(RES/'quant88.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'quant88.jsonl')} if (RES/'quant88.jsonl').exists() else set()
    keys=[f'model.layers.{L}.mlp.{p}_proj' for L in range(36) for p in ('gate','up')]
    for key in keys:
        cf=PK/(key.replace('model.layers.','L').replace('.mlp','_').replace('_proj','')+'.pt')
        if key in done and cf.exists(): continue
        L=int(key.split('.')[2]); gk=f'model.layers.{L}.mlp.gate_proj'
        r=quantize_sphere8(key,bal_H(calmlp[gk],0.75),Hcal_raw=calmlp[gk],blk_in=4096,blk_out=128,rlim_mode='step2')
        torch.save(dict(packed=r['packed'],stats=r['stats']),str(cf))
        rec=dict(key=key,run='Step2_Gwin',p=0.75,G=8,blk_in=4096,blk_out=128,**r['stats'])
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(key,'rms',r['stats']['rms'],'bcd',r['stats']['bcd_sec'],'%.0fs'%(time.time()-t00),flush=True)
        del r; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('QUANT88 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
