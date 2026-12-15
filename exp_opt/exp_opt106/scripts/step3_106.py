"""exp106 Step2: NH2D/Raw64K/NH4D batched-BCD quality+solve on 6 modules + sweeps (gate/down)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, SRC, DEV
from fastcore.quantize import top8_of, sq_full_bulk
from quant106 import quantize_106_module
WORK=Path('../exp_opt106/work'); RES=Path('../exp_opt106/results')
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0','attn',0),('model.layers.1.self_attn.q_proj','attn1','attn',1),
      ('model.layers.1.mlp.gate_proj','mlp1','mlp',1),('model.layers.1.mlp.down_proj','down1','down',1),
      ('model.layers.21.self_attn.v_proj','attn21','attn',21),('model.layers.35.mlp.down_proj','down35','down',35)]
def main():
    t00=time.time()
    lf=open(RES/'step3_106.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step3_106.jsonl')} if (RES/'step3_106.jsonl').exists() else set()
    ev={'WT2':torch.load('../exp_opt90/work/grams90/evalWT2.pt',weights_only=False),
        'C4':torch.load('../exp_opt90/work/grams90/evalC4.pt',weights_only=False),
        'OOD3':torch.load('../exp_opt91/work/grams91/evalOOD3.pt',weights_only=False)}
    tops={}; exl={}
    def metrics(Whf,W,key,gk):
        out={}
        if key not in exl:
            Wx=get_w(EXL3HF,key).float(); exl[key]={}
            for tag,H in ev.items():
                if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
                exl[key][tag]=sq_full_bulk(Whf,Wx,H[gk],tops[(gk,tag)])[0]
            del Wx; gc.collect()
        for tag,H in ev.items():
            if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
            wf=sq_full_bulk(Whf,W,H[gk],tops[(gk,tag)])[0]
            out[f'delta_{tag}']=round(wf-exl[key][tag],3); out[f'sqnr_{tag}']=round(wf,3)
        out['mean3']=round((out['delta_WT2']+out['delta_C4']+out['delta_OOD3'])/3,3)
        return out
    P2=(0.40,0.08); P4a=(0.45,0.20,0.08,0.03)
    jobs=[]
    for key,gk,fam,L in MODS:
        jobs.append((key,gk,fam,L,'V2-L14-NH2D','NH2D_P2B64',dict(bpar=64,gammas=P2)))
        jobs.append((key,gk,fam,L,'V2-L14-Raw64K','Raw64K_P2B64',dict(bpar=64,gammas=P2)))
        jobs.append((key,gk,fam,L,'V4-L15-NH4D','NH4D_P2B64',dict(bpar=64,gammas=P2)))
    # sweeps on gate/down
    for key,gk,fam,L in MODS:
        if key in ('model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj'):
            jobs.append((key,gk,fam,L,'V2-L14-Raw64K','Raw64K_P4aB16',dict(bpar=16,gammas=P4a)))
            jobs.append((key,gk,fam,L,'V2-L14-Raw64K','Raw64K_P2B16',dict(bpar=16,gammas=P2)))
    for key,gk,fam,L in MODS:
        if key=='model.layers.1.mlp.gate_proj':
            jobs.append((key,gk,fam,L,'V2-L14-Raw64K','Raw64K_mult108',dict(bpar=64,gammas=P2,mult=1.08)))
            jobs.append((key,gk,fam,L,'V2-L14-Raw64K','Raw64K_mult114',dict(bpar=64,gammas=P2,mult=1.14)))
    cache={}
    for key,gk,fam,L,variant,run,kw in jobs:
        if (key,run) in done: continue
        if L not in cache:
            cache[L]=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        Hraw=cache[L][fam]
        Whf=get_w(SRC,key).float()
        t0=time.time()
        try:
            r=quantize_106_module(key,Hraw,variant,**kw)
        except Exception as e:
            lf.write(json.dumps(dict(key=key,gk=gk,run=run,error=str(e)))+'\n'); lf.flush()
            print('FAIL',key,run,e,flush=True)
            gc.collect(); torch.cuda.empty_cache(); continue
        m=metrics(Whf,r['W'].float(),key,gk)
        mi=metrics(Whf,r['W_iter0'].float(),key,gk)
        rec=dict(key=key,gk=gk,run=run,**m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],bcd_s=r['stats']['bcd_sec'],
                 iter0_s=r['stats']['iter0_s'],iter0_rms=r['stats']['iter0_rms'],damp_star=r['stats']['damp_star'],Delta_star=r['stats']['Delta_star'],
                 bit_error=r['stats']['bit_error'],parity=r['stats']['parity'],solve_s=r['stats']['solve_s'],
                 iter0_mean3=mi['mean3'],bcd_gain=round(m['mean3']-mi['mean3'],3),wall_s=round(time.time()-t0,1))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
        del r,Whf; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('STEP3_106 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
