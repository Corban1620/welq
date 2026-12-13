"""exp100 Step3: 4-module quality (Prefix8_B + E8P vs v95 vs EXL3): dWT2/dC4/dOOD3 SQNR deltas, RMS, BCD_s."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, SRC, DEV
from packed85 import decode_U85
from packed75 import signs
from fastcore.pack import unpack8_fast, CodecGPU
from fastcore.quantize import top8_of, sq_full_bulk, rms_rel
from quant100 import quantize_prefix_module, decode_prefix_torch
WORK=Path('../exp_opt100/work'); RES=Path('../exp_opt100/results')
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.1.self_attn.q_proj','attn1','attn',1),('model.layers.1.mlp.gate_proj','mlp1','mlp',1),
      ('model.layers.1.mlp.down_proj','down1','down',1),('model.layers.35.mlp.down_proj','down35','down',35)]
def main():
    t00=time.time()
    lf=open(RES/'step3_100.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step3_100.jsonl')} if (RES/'step3_100.jsonl').exists() else set()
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
                xf,xb=sq_full_bulk(Whf,Wx,H[gk],tops[(gk,tag)]); exl[key][tag]=(xf,xb)
            del Wx; gc.collect()
        for tag,H in ev.items():
            if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
            wf,wb=sq_full_bulk(Whf,W,H[gk],tops[(gk,tag)]); xf,xb=exl[key][tag]
            out[f'delta_{tag}']=round(wf-xf,3); out[f'delta_{tag}_bulk']=round(wb-xb,3)
            out[f'sqnr_{tag}']=round(wf,3)
        return out
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    cg=CodecGPU()
    for key,gk,fam,L in MODS:
        Whf=get_w(SRC,key).float(); M,N=Whf.shape
        # v95 row
        if (key,'v95') not in done:
            ent=ckpt['matrices'][key]; pu=ent['packed_u64']
            hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
            rw,k=unpack8_fast(hi,lo)
            V=cg.decode(torch.from_numpy(k.reshape(-1)).to(DEV),torch.from_numpy(rw.reshape(-1)).to(DEV)).reshape(M,N).float()
            din=torch.tensor(signs(N),dtype=torch.float32,device=DEV); dout=torch.tensor(signs(M),dtype=torch.float32,device=DEV)
            W95=decode_U85(V,ent['su'].float().to(DEV),ent['sv'].float().to(DEV),torch.ones(N,device=DEV),din,dout,4096,128).to(torch.bfloat16)
            m=metrics(Whf,W95.float().cpu(),key,gk)
            rec=dict(key=key,gk=gk,run='v95',**m,rms=round(rms_rel(W95.float().cpu(),Whf),4))
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
            del V,W95,rw,k; gc.collect(); torch.cuda.empty_cache()
        # quantize runs
        G=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        Hraw=G[fam]
        for run,cfgname,fixed16 in [('Prefix8_B','Prefix8_B',False),('E8P_fixed16','E8P_FIXED16',True)]:
            if (key,run) in done: continue
            t0=time.time()
            r=quantize_prefix_module(key,Hraw,cfgname,fixed16=fixed16)
            m=metrics(Whf,r['W'].float(),key,gk)
            rec=dict(key=key,gk=gk,run=run,**m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],bcd_s=r['stats']['bcd_sec'],
                     iter0_s=r['stats']['iter0_s'],iter0_rms=r['stats']['iter0_rms'],damp_star=r['stats']['damp_star'],
                     bit_error=r['stats']['bit_error'],parity=r['stats']['parity'],refit=r['stats']['refit_accept'],
                     wall_s=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        del G,Whf; gc.collect()
    lf.close(); print('STEP3 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
