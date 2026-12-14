"""exp102 Step0 autopsy: iter0 vs post-BCD (v95 Sphere8 vs Sym8-1024), tail-clipping stats, K=1024 solver control."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed84 import iter0_initB84
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, top8_of, sq_full_bulk, codebook
from quant101 import CB101, iter0_initB_sym, encode_unit, quantize_sym_module
from cslq import quantize as CQ
WORK=Path('../exp_opt102/work'); RES=Path('../exp_opt102/results')
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0','attn',0,0.05),('model.layers.1.self_attn.q_proj','attn1','attn',1,0.10),
      ('model.layers.1.mlp.gate_proj','mlp1','mlp',1,0.05),('model.layers.1.mlp.down_proj','down1','down',1,0.38),
      ('model.layers.21.self_attn.v_proj','attn21','attn',21,0.05),('model.layers.35.mlp.down_proj','down35','down',35,0.10)]
def main():
    t00=time.time()
    lf=open(RES/'autopsy102.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    post101={}
    for l in open('../exp_opt101/results/step3_101.jsonl'):
        r=json.loads(l)
        if r['run'] in ('v95','Sym8-1024'): post101[(r['key'],r['run'])]=r
    ev={'WT2':torch.load('../exp_opt90/work/grams90/evalWT2.pt',weights_only=False),
        'C4':torch.load('../exp_opt90/work/grams90/evalC4.pt',weights_only=False),
        'OOD3':torch.load('../exp_opt91/work/grams91/evalOOD3.pt',weights_only=False)}
    tops={}; exl={}
    def mean3_of(Whf,W,key,gk):
        if key not in exl:
            Wx=get_w(EXL3HF,key).float(); exl[key]={}
            for tag,H in ev.items():
                if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
                exl[key][tag]=sq_full_bulk(Whf,Wx,H[gk],tops[(gk,tag)])[0]
            del Wx; gc.collect()
        ds=[]
        for tag,H in ev.items():
            if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
            wf=sq_full_bulk(Whf,W,H[gk],tops[(gk,tag)])[0]
            ds.append(wf-exl[key][tag])
        return round(sum(ds)/3,3)
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cb=CB101()
    U1024=cb['templates']['Sym8-1024']
    unorms=U1024.norm(dim=1)
    lut_stats=dict(max=float(unorms.max()),p99=float(unorms.quantile(0.99)),mean=float(unorms.mean()))
    log(dict(kind='lut_norms',config='Sym8-1024',**lut_stats))
    for key,gk,fam,L,damp95 in MODS:
        Whf=get_w(SRC,key).float(); M,N=Whf.shape
        G=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        Hraw=G[fam]
        Hc=bal_H(Hraw,0.65)
        ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
        hs=hscale(ctx)
        su_eff=(ctx['su']*crms*PROD8*1.04).half().float()
        U=ctx['W_rot']/su_eff[:,None]
        # --- v95 iter0 (Sphere8 InitB at quant92 damp) ---
        H_it=ctx['H_rot']+damp95*hs*ctx['M_rms']
        V0i,kci,ovfi,eseci=iter0_initB84(U,H_it,8,32,None)
        W0i=decode_U85(V0i,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],4096,128).cpu()
        m_v95_i=mean3_of(Whf,W0i,key,gk); rms_v95_i=round(rms_rel(W0i,Whf),4)
        del W0i,V0i; gc.collect()
        # --- Sym8-1024 iter0 (exp101 settings per module from step3_101) ---
        pr=post101.get((key,'Sym8-1024'),{})
        Delta=pr.get('Delta_star',1.0); damp_s=pr.get('damp_star',0.5)
        H_it2=ctx['H_rot']+damp_s*hs*ctx['M_rms']
        V0s,esecs=iter0_initB_sym(U,H_it2,'Sym8-1024',Delta)
        W0s=decode_U85(V0s,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],4096,128).cpu()
        m_sym_i=mean3_of(Whf,W0s,key,gk); rms_sym_i=round(rms_rel(W0s,Whf),4)
        # --- clipping stats on LDLQ targets (collect during a fresh InitB pass) ---
        clip=None
        if key in ('model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj'):
            # targets: run LDLQ loop collecting final t per block (mirror of iter0_initB_sym internals)
            nb=N//8; ng=nb//8
            LL=CQ.block_ldl(H_it2,8)
            Vall=torch.zeros_like(U); Ttgt=torch.zeros_like(U)
            def Q(t):
                P,c,s=encode_unit(t/Delta,'Sym8-1024')
                return P*Delta
            for g in range(ng-1,-1,-1):
                b0=g*8; b1=(g+1)*8; c0=b0*8; c1=b1*8
                t_ext=torch.zeros(M,8,8,device=DEV)
                for gi in range(8):
                    b=b0+gi; sl=slice(b*8,(b+1)*8)
                    t=U[:,sl].clone()
                    if c1<N:
                        err=U[:,c1:]-Vall[:,c1:]
                        t=t+err@LL[c1:,b*8:(b+1)*8]
                    t_ext[:,gi,:]=t
                Vg=torch.zeros(M,8,8,device=DEV)
                for gi in range(7,-1,-1):
                    b=b0+gi
                    t=t_ext[:,gi,:].clone()
                    if gi+1<8:
                        err=(t_ext[:,gi+1:,:]-Vg[:,gi+1:,:]).reshape(M,-1)
                        t=t+err@LL[(b+1)*8:c1,b*8:(b+1)*8]
                    Ttgt[:,b*8:(b+1)*8]=t
                    Vg[:,gi,:]=Q(t)
                Vall[:,c0:c1]=Vg.reshape(M,64)
            tn=(Ttgt.reshape(-1,8)/Delta).norm(dim=1)
            umax=lut_stats['max']
            clipped=tn>umax
            # H-weighted MSE share: block-diag H_rot
            E=(Ttgt-Vall).reshape(-1,8)
            Hbb=torch.stack([ctx['H_rot'][b:b+8,b:b+8] for b in range(0,N,8)])
            E3=E.reshape(M,-1,8)
            err_b=torch.einsum('mbi,bij,mbj->mb',E3,Hbb,E3).reshape(-1)
            tot=float(err_b.sum()); fromclip=float(err_b[clipped].sum())
            clip=dict(p95=float(tn.quantile(0.95)),p99=float(tn.quantile(0.99)),p999=float(tn.quantile(0.999)),max=float(tn.max()),
                      frac_over_max=float(clipped.float().mean()),h_mse_share_from_clipped=float(fromclip/max(tot,1e-30)))
            del Vall,Ttgt,tn,E,err_b; gc.collect()
        post_v95=post101.get((key,'v95'),{}).get('mean3')
        post_sym=post101.get((key,'Sym8-1024'),{}).get('mean3')
        log(dict(kind='autopsy',key=key,gk=gk,
                 v95_iter0_mean3=m_v95_i,v95_iter0_rms=rms_v95_i,v95_post_mean3=post_v95,
                 v95_bcd_gain=(round(post_v95-m_v95_i,3) if post_v95 is not None else None),
                 sym_iter0_mean3=m_sym_i,sym_iter0_rms=rms_sym_i,sym_post_mean3=post_sym,
                 sym_bcd_gain=(round(post_sym-m_sym_i,3) if post_sym is not None else None),
                 sym_damp=damp_s,sym_Delta=Delta,clip=clip))
        del W0s,V0s,U,ctx; gc.collect(); torch.cuda.empty_cache()
        print(key.split('.')[-1],'done %.0fs'%(time.time()-t00),flush=True)
    # --- K=1024 solver control on L1q + L1down ---
    for key,gk,fam,L,damp95 in [m for m in MODS if m[0] in ('model.layers.1.self_attn.q_proj','model.layers.1.mlp.down_proj')]:
        Whf=get_w(SRC,key).float()
        G=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        Hraw=G[fam]
        t0=time.time()
        r=quantize_sym_module(key,Hraw,'Sym8-1024',bcdK=1024)
        m=mean3_of(Whf,r['W'].float(),key,gk)
        log(dict(kind='control_K1024',key=key,mean3=m,rms=r['stats']['rms'],bcd_s=r['stats']['bcd_sec'],
                 delta_vs_exp101=round(m-post101[(key,'Sym8-1024')]['mean3'],3),wall_s=round(time.time()-t0,1)))
        del r,Whf,G; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('AUTOPSY DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
