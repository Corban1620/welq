"""exp87 Part A2: L0-11 (and all36 control) v_proj forensic: model_v83 vs EXL3 on H_eval/H_cal."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from safetensors import safe_open
from pathlib import Path
RES=Path('../exp_opt87/results'); V83=Path('../exp_opt83/work/model_v83')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
def sq(Whf,W,Hg,top):
    Wg=W.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
    def J(E_,bulk=False):
        Jf=float(((E_@Hg)*E_).sum())
        if not bulk: return Jf
        proj=E_@top[1][:,:8]; return Jf-float(((proj**2)*top[0][:8][None,:]).sum())
    Jr=J(Wf); Jrb=J(Wf,True)
    s_f=-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)); s_b=-10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30))
    r_=float(((Wg-Wf)**2).mean().sqrt()/Wf.square().mean().sqrt())
    return s_f,s_b,r_
def main():
    t00=time.time()
    geval=torch.load('../exp_opt87/work/grams87_eval.pt',weights_only=False)
    cal=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    lf=open(RES/'partA2_v87.jsonl','a')
    done={json.loads(l)['layer'] for l in open(RES/'partA2_v87.jsonl')} if (RES/'partA2_v87.jsonl').exists() else set()
    with safe_open(str(EXL3),framework='pt') as fx:
        for L in range(36):
            if L in done: continue
            key=f'model.layers.{L}.self_attn.v_proj'
            Whf=get_w(SRC,key).float()
            Ww=get_w(V83,key).float(); Wx=P41.dequant(fx,key).T.contiguous().float()
            He=geval[key]; Hg=He.to(DEV)
            vals,vecs=torch.linalg.eigh(Hg); top=(vals[-8:].flip(0).contiguous(),vecs[:,-8:].flip(1).contiguous())
            sw,sbw,rw=sq(Whf,Ww,Hg,top); se,sbe,re=sq(Whf,Wx,Hg,top)
            dc=cal[key].float().diagonal()
            rec=dict(key=key,layer=L,welq_evl=round(sw,3),exl3_evl=round(se,3),delta_evl=round(sw-se,3),
                     welq_bulk=round(sbw,3),exl3_bulk=round(sbe,3),delta_bulk=round(sbw-sbe,3),
                     welq_rms=round(rw,4),exl3_rms=round(re,4),maxd=round(float((Ww-Whf).abs().max()),4),
                     diag_max=float(dc.max()),diag_median=float(dc.median()))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print('A2 L',L,'%.0fs'%(time.time()-t00),flush=True)
            del Hg,vals,vecs,Ww,Wx; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('PARTA2 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
