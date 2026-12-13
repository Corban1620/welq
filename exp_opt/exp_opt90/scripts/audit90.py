"""exp90 Part A.2: 10-module audit: v89 vs EXL3 d_WT2, d_C4, d_C4_bulk + cos(Hcal_WT2, Heval_C4/WT2)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import get_w, SRC, DEV
from quant_core90 import top8_of, sq_full_bulk, rms_rel
from pathlib import Path
WORK=Path('../exp_opt90/work'); RES=Path('../exp_opt90/results'); GD=WORK/'grams90'
V89=Path('../exp_opt89/work/model_v89'); EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0'),('model.layers.1.self_attn.q_proj','attn1'),
      ('model.layers.1.self_attn.k_proj','attn1'),('model.layers.1.mlp.gate_proj','mlp1'),
      ('model.layers.2.mlp.gate_proj','mlp2'),('model.layers.1.mlp.down_proj','down1'),
      ('model.layers.16.self_attn.o_proj','o16'),('model.layers.21.self_attn.v_proj','attn21'),
      ('model.layers.7.mlp.up_proj','mlp7'),('model.layers.35.mlp.down_proj','down35')]
def cosH(A,B):
    a=A.float().to(DEV).double(); b=B.float().to(DEV).double()
    v=float((a*b).sum()/(a.norm()*b.norm())); del a,b; gc.collect(); torch.cuda.empty_cache()
    return v
def main():
    t00=time.time()
    evC=torch.load(str(GD/'evalC4.pt'),weights_only=False)
    evW=torch.load(str(GD/'evalWT2.pt'),weights_only=False)
    calW_mlp=torch.load(str(GD/'calWT2_mlp.pt'),weights_only=False)
    allv=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    lf=open(RES/'audit90.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'audit90.jsonl')} if (RES/'audit90.jsonl').exists() else set()
    for key,gk in MODS:
        if key in done: continue
        Whf=get_w(SRC,key).float(); Wv=get_w(V89,key).float(); Wx=get_w(EXL3HF,key).float()
        topW=top8_of(evW[gk]); topC=top8_of(evC[gk])
        vw_f,vw_b=sq_full_bulk(Whf,Wv,evW[gk],topW); xw_f,xw_b=sq_full_bulk(Whf,Wx,evW[gk],topW)
        vc_f,vc_b=sq_full_bulk(Whf,Wv,evC[gk],topC); xc_f,xc_b=sq_full_bulk(Whf,Wx,evC[gk],topC)
        if gk.startswith('attn'):
            L=int(gk[4:]); Hcal=allv[f'model.layers.{L}.self_attn.v_proj']
        elif gk.startswith('mlp'):
            Hcal=calW_mlp[gk]
        elif gk=='o16':
            Hcal=torch.load('../exp_opt89/work/grams89_od/L16.pt',weights_only=False)['model.layers.16.self_attn.o_proj']
        else:
            L=int(gk[4:]); Hcal=torch.load(f'../exp_opt89/work/grams89_od/L{L}.pt',weights_only=False)[f'model.layers.{L}.mlp.down_proj']
        rec=dict(key=key,gram=gk,
                 delta_WT2=round(vw_f-xw_f,3),delta_WT2_bulk=round(vw_b-xw_b,3),
                 delta_C4=round(vc_f-xc_f,3),delta_C4_bulk=round(vc_b-xc_b,3),
                 v89_WT2=round(vw_f,3),exl3_WT2=round(xw_f,3),v89_C4=round(vc_f,3),exl3_C4=round(xc_f,3),
                 cos_calWT2_evalC4=round(cosH(Hcal,evC[gk]),4),cos_calWT2_evalWT2=round(cosH(Hcal,evW[gk]),4),
                 rms_v89=round(rms_rel(Wv,Whf),4))
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(key,'dWT2',rec['delta_WT2'],'dC4',rec['delta_C4'],'dC4b',rec['delta_C4_bulk'],'cosC4',rec['cos_calWT2_evalC4'],'cosWT2',rec['cos_calWT2_evalWT2'],'%.0fs'%(time.time()-t00),flush=True)
        del Whf,Wv,Wx,Hcal; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('AUDIT90 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
