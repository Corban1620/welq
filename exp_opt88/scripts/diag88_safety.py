"""exp88 Step1.2: L0-3 gate/up safety: p=0.75 vs p=1.0 Sphere8 blk4096 cal256 R0 (+ v83 ref rows)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from quant_core88 import quantize_sphere8, bal_H, rms_rel
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt88/work'); RES=Path('../exp_opt88/results')
V83=Path('../exp_opt83/work/model_v83')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
KEYS=[f'model.layers.{L}.mlp.{p}_proj' for L in range(4) for p in ('gate','up')]
def main():
    t00=time.time()
    calmlp=np=None
    import numpy as _np
    calmlp=torch.load('../exp_opt87/work/grams87_cal256_mlp.pt',weights_only=False)
    ev03=torch.load(str(WORK/'grams88_eval_mlp03.pt'),weights_only=False)
    ev87=torch.load('../exp_opt87/work/grams87_eval.pt',weights_only=False)
    def heval(key):
        gk=key.split('.mlp.')[0]+'.mlp.gate_proj'
        return ev03[gk] if gk in ev03 else ev87[gk]
    tops={}; exl={}
    def metrics(Whf,W,key,fx):
        He=heval(key); Hg=He.to(DEV)
        if key not in tops:
            vals,vecs=torch.linalg.eigh(Hg)
            tops[key]=(vals[-8:].flip(0).contiguous(),vecs[:,-8:].flip(1).contiguous())
        tv=tops[key]
        def sqb(W_):
            Wg=W_.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
            def J(E_,bulk=False):
                Jf=float(((E_@Hg)*E_).sum())
                if not bulk: return Jf
                proj=E_@tv[1][:,:8]; return Jf-float(((proj**2)*tv[0][:8][None,:]).sum())
            Jr=J(Wf); Jrb=J(Wf,True)
            return (-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)), -10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30)))
        sw,sbw=sqb(W.float().cpu())
        if key not in exl:
            Wx=P41.dequant(fx,key).T.contiguous().float(); se,sbe=sqb(Wx)
            exl[key]=(round(se,3),round(sbe,3),round(rms_rel(Wx,Whf),4))
            del Wx
        se,sbe,re=exl[key]
        del Hg; gc.collect(); torch.cuda.empty_cache()
        return dict(welq_evl=round(sw,3),welq_bulk=round(sbw,3),exl3_evl=se,exl3_bulk=sbe,exl3_rms=re,
                    delta_evl=round(sw-se,3),delta_bulk=round(sbw-sbe,3),rms=round(rms_rel(W.float().cpu(),Whf),4),
                    maxd=round(float((W.float().cpu()-Whf).abs().max()),4))
    lf=open(RES/'safety88.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'safety88.jsonl')} if (RES/'safety88.jsonl').exists() else set()
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in KEYS:
            Whf=get_w(SRC,key).float()
            if (key,'G0_v83') not in done:
                W=get_w(V83,key).float(); m=metrics(Whf,W,key,fx)
                lf.write(json.dumps(dict(key=key,run='G0_v83',p=None,G=4,blk_in=128,blk_out=128,**m,bcd_sec=0.0,iter0_s=None,bit_error=0.0,parity=0.0))+'\n'); lf.flush()
                del W; gc.collect()
            gk=key.split('.mlp.')[0]+'.mlp.gate_proj'
            for p in (0.75,1.0):
                run=f'S8_p{p}'
                if (key,run) in done: continue
                r=quantize_sphere8(key,bal_H(calmlp[gk],p),Hcal_raw=calmlp[gk],blk_in=4096,blk_out=128,rlim_mode='exp87')
                m=metrics(Whf,r['W'],key,fx)
                rec=dict(key=key,run=run,p=p,G=8,blk_in=4096,blk_out=128,**m,
                         bcd_sec=r['stats']['bcd_sec'],iter0_s=r['stats']['iter0_s'],
                         bit_error=r['stats']['bit_error'],parity=r['stats']['parity'],damp_star=r['stats']['damp_star'])
                lf.write(json.dumps(rec)+'\n'); lf.flush()
                print(key.split('.')[2],key.split('.')[-1],'p',p,'De',m['delta_evl'],'Db',m['delta_bulk'],'%.0fs'%(time.time()-t00),flush=True)
                del r; gc.collect(); torch.cuda.empty_cache()
            del Whf; gc.collect()
    lf.close(); print('SAFETY88 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
