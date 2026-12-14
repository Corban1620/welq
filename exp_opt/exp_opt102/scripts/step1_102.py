"""exp102 Step1: 6-module bake-off (HT/Emp/2048HT/E8Core/GScale2006/GScale2069) vs EXL3/v95."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, SRC, DEV
from fastcore.quantize import top8_of, sq_full_bulk
from quant102 import quantize_102_module
WORK=Path('../exp_opt102/work'); RES=Path('../exp_opt102/results')
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0','attn',0),('model.layers.1.self_attn.q_proj','attn1','attn',1),
      ('model.layers.1.mlp.gate_proj','mlp1','mlp',1),('model.layers.1.mlp.down_proj','down1','down',1),
      ('model.layers.21.self_attn.v_proj','attn21','attn',21),('model.layers.35.mlp.down_proj','down35','down',35)]
CONFIGS=['Sym8-1024-HT','Sym8-1024-Emp','Sym8-2048-HT','E8-Core1024','GScale2006','GScale2069']
def main():
    t00=time.time()
    lf=open(RES/'step1_102.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step1_102.jsonl')} if (RES/'step1_102.jsonl').exists() else set()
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
    for key,gk,fam,L in MODS:
        Whf=get_w(SRC,key).float()
        G=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        Hraw=G[fam]
        for cfgname in CONFIGS:
            if (key,cfgname) in done: continue
            t0=time.time()
            try:
                r=quantize_102_module(key,Hraw,cfgname)
            except Exception as e:
                lf.write(json.dumps(dict(key=key,gk=gk,run=cfgname,error=str(e)))+'\n'); lf.flush()
                print('FAIL',key,cfgname,e,flush=True)
                gc.collect(); torch.cuda.empty_cache()
                continue
            m=metrics(Whf,r['W'].float(),key,gk)
            rec=dict(key=key,gk=gk,run=cfgname,**m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],bcd_s=r['stats']['bcd_sec'],
                     iter0_s=r['stats']['iter0_s'],iter0_rms=r['stats']['iter0_rms'],damp_star=r['stats']['damp_star'],Delta_star=r['stats']['Delta_star'],
                     bit_error=r['stats']['bit_error'],parity=r['stats']['parity'],wall_s=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        del G,Whf; gc.collect()
    lf.close(); print('STEP1_102 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
