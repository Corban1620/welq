"""exp73 Part 2c: high-gamma BCD on mult01/mult05 iter0 (bf16 files) for L0k margin check."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt73/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import sq_metrics, get_w, SRC, DEV
from fastbcd66 import build_balanced_ivf
from fastbcd71 import bcd_v71
from pathlib import Path
WORK=Path('../exp_opt73/work'); RES=Path('../exp_opt73/results'); KEY='model.layers.0.self_attn.k_proj'
def main():
    grams=torch.load(str(WORK/'grams73.pt'),weights_only=False)
    Hc=grams[KEY]['Hcal']; He=grams[KEY]['Heval']
    C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    Whf=get_w(SRC,KEY).float()
    lf=open(RES/'diag73c.jsonl','a')
    for src in ['bfloor0_mult01','bfloor0_mult05','bfloor0_ladder']:
        W0=torch.load(str(WORK/f'iter0_{src}.pt'),weights_only=True).float()  # engine, bf16-rounded
        for vname,gam,P,probes,K in [(f'bcd_higamma_{src}',(0.8,0.6,0.4,0.3),4,(3,2,2),32),
                                     (f'bcd_higammaP6_{src}',(0.8,0.6,0.5,0.4,0.3,0.2),6,(3,2,2),32)]:
            t=time.time()
            Wb,trig=bcd_v71(Whf.to(DEV),W0.T.contiguous().to(DEV),Hc.float().to(DEV),C,ivf,gammas=gam,nprobes=probes,P=P,rms_limit=0.335,K=K)
            Wb=Wb.cpu().float(); Wbb=Wb.to(torch.bfloat16).float()
            torch.save(Wb.to(torch.bfloat16),str(WORK/f'cand_0_k_{vname}.pt'))
            rec=dict(variant=vname,trig=trig,sec=round(time.time()-t,1),
                     fp32=dict(cal=sq_metrics(Whf,Wb,Hc),evl=sq_metrics(Whf,Wb,He)),
                     bf16=dict(cal=sq_metrics(Whf,Wbb,Hc),evl=sq_metrics(Whf,Wbb,He)))
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(vname,rec['bf16'],flush=True)
    lf.close(); print('73C DONE')
if __name__=='__main__': main()
