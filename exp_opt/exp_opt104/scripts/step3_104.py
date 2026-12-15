"""exp104 Step3(col256): 6 modules x {V2-L14, V4, V2-L12} + 16x16 control (L1q/L21v iter0)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, SRC, DEV
from packed85 import build_ctx85, decode_U85
from fastcore.quantize import top8_of, sq_full_bulk, bal_H, hscale, PROD8, codebook
from quant104 import quantize_col256_module, encode_col, get_emit104
from trellis103 import viterbi_encode, decode_tiles
WORK=Path('../exp_opt104/work'); RES=Path('../exp_opt104/results')
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0','attn',0),('model.layers.1.self_attn.q_proj','attn1','attn',1),
      ('model.layers.1.mlp.gate_proj','mlp1','mlp',1),('model.layers.1.mlp.down_proj','down1','down',1),
      ('model.layers.21.self_attn.v_proj','attn21','attn',21),('model.layers.35.mlp.down_proj','down35','down',35)]
def main():
    t00=time.time()
    lf=open(RES/'step3_104.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step3_104.jsonl')} if (RES/'step3_104.jsonl').exists() else set()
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
        Whf=get_w(SRC,key).float(); M,N=Whf.shape
        G=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        Hraw=G[fam]
        for variant in ['V2-L14-ICDF','V4-L16-Sym4','V2-L12-ICDF']:
            if (key,variant+'-Col256') in done: continue
            t0=time.time()
            try:
                r=quantize_col256_module(key,Hraw,variant)
            except Exception as e:
                lf.write(json.dumps(dict(key=key,gk=gk,run=variant+'-Col256',error=str(e)))+'\n'); lf.flush()
                print('FAIL',key,variant,e,flush=True)
                gc.collect(); torch.cuda.empty_cache(); continue
            m=metrics(Whf,r['W'].float(),key,gk)
            mi=metrics(Whf,r['W_iter0'].float(),key,gk)
            rec=dict(key=key,gk=gk,run=variant+'-Col256',**m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],bcd_s=r['stats']['bcd_sec'],
                     iter0_s=r['stats']['iter0_s'],iter0_rms=r['stats']['iter0_rms'],damp_star=r['stats']['damp_star'],Delta_star=r['stats']['Delta_star'],
                     bit_error=r['stats']['bit_error'],parity=r['stats']['parity'],solve_s=r['stats']['solve_s'],
                     iter0_mean3=mi['mean3'],bcd_gain=round(m['mean3']-mi['mean3'],3),wall_s=round(time.time()-t0,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        # 16x16 control (iter0 only) on L1q + L21v
        if key in ('model.layers.1.self_attn.q_proj','model.layers.21.self_attn.v_proj') and (key,'Tile16x16-iter0') not in done:
            try:
                C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
                ctx=build_ctx85(Whf,bal_H(Hraw,0.65),Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
                su_eff=(ctx['su']*crms*PROD8*1.04).half().float()
                U=ctx['W_rot']/su_eff[:,None]
                emit,meta=get_emit104('V2-L14-ICDF')
                # 16x16 tiles: blocks [M/16, N/16, 256] flattened
                Ut=U.reshape(M//16,16,N//16,16).permute(0,2,1,3).reshape(-1,256)/0.962185
                words=viterbi_encode(Ut.contiguous(),emit,meta)
                P=decode_tiles(words,emit,meta,Ut.shape[0])*0.962185
                Wc=decode_U85(P.reshape(M//16,N//16,16,16).permute(0,2,1,3).reshape(M,N),su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
                mc=metrics(Whf,Wc.float().cpu(),key,gk)
                rec=dict(key=key,gk=gk,run='Tile16x16-iter0',**mc,note='plain encode (no LDLQ), Delta=0.962185')
                lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
                del Ut,P,Wc,ctx; gc.collect(); torch.cuda.empty_cache()
            except Exception as e:
                lf.write(json.dumps(dict(key=key,gk=gk,run='Tile16x16-iter0',error=str(e)))+'\n'); lf.flush()
                print('FAIL control',key,e,flush=True)
                gc.collect(); torch.cuda.empty_cache()
        del G,Whf; gc.collect()
    lf.close(); print('STEP3_104 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
