"""exp113 Step1: full 36-layer sequential propagated H_q replay quantization (252 matrices, V2-L14-ICDF Col256, exact 2.006284 bpw) with per-layer crash-resumable checkpoints."""
import sys,os,json,time,math,gc,torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from layerlib113 import LayerRunner, embed_tokens_cpu
from quant113 import quantize_113_module
from codebooks110 import build_luts
from diag73 import SRC
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results'); LD=WORK/'layers_v113'
DEV=torch.device('cuda:0')
PROJ=[('self_attn.q_proj','attn','q'),('self_attn.k_proj','attn','k'),('self_attn.v_proj','attn','v'),
      ('self_attn.o_proj','o','o'),('mlp.gate_proj','mlp','gate'),('mlp.up_proj','mlp','up'),('mlp.down_proj','down','down')]
def trimix_windows():
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:128*1024]
    ftoks=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:2000])
    wtoks=torch.tensor(tok.encode(text,add_special_tokens=False)[:64*1024],dtype=torch.long)
    wins=[]
    for toks in (ctoks,ftoks,wtoks):
        for i in range(len(toks)//1024): wins.append(toks[i*1024:(i+1)*1024])
    assert len(wins)==256 and sum(len(w) for w in wins)==262144
    return wins
def resolve_recipe(recipe,L,type_):
    p=recipe.get('p_default',0.65); mult=recipe.get('mult_default',1.08)
    for rule in recipe.get('p_rules',[]):
        if rule['layers'][0]<=L<=rule['layers'][1] and (rule.get('types','all')=='all' or type_ in rule['types']):
            p=float(rule['p'])
    for rule in recipe.get('mult_rules',[]):
        if rule['layers'][0]<=L<=rule['layers'][1] and (rule.get('types','all')=='all' or type_ in rule['types']):
            mult=float(rule['mult'])
    su=recipe.get('su_mode','default')
    if isinstance(su,dict):
        su=su.get('default','default')
    return p,mult,su
def accum_gram(gram, x):
    z=x.reshape(-1,x.shape[-1]).to(torch.bfloat16)
    g=(z.T@z).float().cpu()
    return g if gram is None else gram+g
def finalize_H(g,ntok):
    H=(g/ntok).float(); H=((H+H.T)/2).contiguous(); assert torch.isfinite(H).all(); return H
def log_row(f,rec):
    f.write(json.dumps(rec)+'\n'); f.flush()
def main():
    t00=time.time(); LD.mkdir(parents=True,exist_ok=True)
    recipe_path=WORK/'lock_recipe113.json'
    recipe=json.load(open(str(recipe_path))) if recipe_path.exists() else dict(p_default=0.65,mult_default=1.08,su_mode='default',lam=0.0)
    lam=float(recipe.get('lam',0.0))
    D=LayerRunner(SRC)
    wins=trimix_windows()
    state_path=LD/'Xq_state.pt'
    if state_path.exists():
        st=torch.load(str(state_path),weights_only=False,map_location='cpu')
        X=st['X'].contiguous(); start=int(st['layer_after'])
        assert X.shape==(256,1024,4096) and X.dtype==torch.bfloat16
        print('resume from layer_after',start,'%.0fs'%(time.time()-t00),flush=True)
    else:
        X=embed_tokens_cpu(SRC,wins).contiguous(); start=0
        print('start fresh embed X',tuple(X.shape),'%.0fs'%(time.time()-t00),flush=True)
    # validate contiguous layer files up to start
    for L in range(start):
        assert (LD/f'layer_{L}.pt').exists(), f'missing layer_{L}.pt for start={start}'
    lf=open(RES/'full252_113.jsonl','a')
    llf=open(RES/'step1_layers113.jsonl','a')
    N=256; T=1024; ntok=N*T
    pe=D.pe(T)
    for L in range(start,36):
        tl0=time.time(); D.load_teacher(L)
        layer_rec={'layer':L,'matrices':{}}
        # ---------- attention sub-block ----------
        tc0=time.time(); g=None
        for b0 in range(0,N,4):
            b1=min(N,b0+4); xb=X[b0:b1].to(DEV)
            with torch.inference_mode(): xnorm=D.layer.input_layernorm(xb)
            g=accum_gram(g,xnorm); del xb,xnorm
        H_attn=finalize_H(g,ntok); del g; torch.cuda.empty_cache()
        cap_attn_in=time.time()-tc0
        # Hq vs Ht diagnostic
        htfile=Path(f'../exp_opt92/work/grams92/full/L{L}.pt')
        ht_rel=None
        if htfile.exists():
            Ht=torch.load(str(htfile),weights_only=False,map_location='cpu')['attn'].float()
            ht_rel=round(float((H_attn-Ht).norm()/max(Ht.norm(),1e-30)),6); del Ht
        if lam>0:
            Ht2=torch.load(str(htfile),weights_only=False,map_location='cpu')['attn'].float()
            H_attn=((1-lam)*H_attn+lam*Ht2).contiguous(); del Ht2
        # quantize q,k,v
        qkv_stats={}; qkv_caps={}
        for suffix,gk,type_ in PROJ[:3]:
            key=f'model.layers.{L}.{suffix}'; p,mult,su=resolve_recipe(recipe,L,type_)
            t1=time.time()
            r=quantize_113_module(key,H_attn,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),mult=mult,cap=0.328,p_bal=p,su_mode=su)
            st=r['stats']; assert st['bit_error']==0.0,(key,st)
            layer_rec['matrices'][key]=dict(packed_u4=r['packed_u4'].contiguous(),su=r['su'].half().contiguous(),sv=r['sv'].half().contiguous(),
                stats=st,p_bal=p,mult=mult,rows=st['rows'],cols=st['cols'])
            D.set_weight('self_attn',suffix.split('.')[-1], r['W'])
            # set_weight expects attr name q_proj etc; fix mapping below
            qkv_stats[key]=st; qkv_caps[key]=round(time.time()-t1,1)
            log_row(lf,dict(key=key,layer=L,type=type_,gram='Hq_attn',p_bal=p,mult=mult,hq_ht_rel=ht_rel,capture_s=round(cap_attn_in,1),wall_s=round(time.time()-t1,1),**st))
            print('Q L%d %s p%.2f mult%.2f %s rms %.4f iter0 %.1f bcd %.1f pack %.1f %.0fs'%(L,type_,p,mult,su,st['rms'],st['iter0_s'],st['bcd_sec'],st['pack_s'],time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        # attention pass A: capture o_proj input with o_proj identity
        tc0=time.time(); g=None
        orig_o=D.layer.self_attn.o_proj; D.layer.self_attn.o_proj=torch.nn.Identity()
        for b0 in range(0,N,4):
            b1=min(N,b0+4); xb=X[b0:b1].to(DEV)
            with torch.inference_mode():
                xnorm=D.layer.input_layernorm(xb)
                ctx,_=D.layer.self_attn(xnorm,position_embeddings=pe,attention_mask=None,cache=None,use_cache=False)
            g=accum_gram(g,ctx); del xb,xnorm,ctx
        D.layer.self_attn.o_proj=orig_o
        H_o=finalize_H(g,ntok); del g; torch.cuda.empty_cache()
        cap_o_in=time.time()-tc0
        ht_rel_o=None
        if htfile.exists():
            Ht=torch.load(str(htfile),weights_only=False,map_location='cpu')['o'].float()
            ht_rel_o=round(float((H_o-Ht).norm()/max(Ht.norm(),1e-30)),6); del Ht
        if lam>0:
            Ht2=torch.load(str(htfile),weights_only=False,map_location='cpu')['o'].float()
            H_o=((1-lam)*H_o+lam*Ht2).contiguous(); del Ht2
        key=f'model.layers.{L}.self_attn.o_proj'; p,mult,su=resolve_recipe(recipe,L,'o'); t1=time.time()
        r=quantize_113_module(key,H_o,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),mult=mult,cap=0.328,p_bal=p,su_mode=su)
        st=r['stats']; assert st['bit_error']==0.0
        layer_rec['matrices'][key]=dict(packed_u4=r['packed_u4'].contiguous(),su=r['su'].half().contiguous(),sv=r['sv'].half().contiguous(),stats=st,p_bal=p,mult=mult,rows=st['rows'],cols=st['cols'])
        D.set_weight('self_attn','o_proj',r['W'])
        log_row(lf,dict(key=key,layer=L,type='o',gram='Hq_o',p_bal=p,mult=mult,hq_ht_rel=ht_rel_o,capture_s=round(cap_o_in,1),wall_s=round(time.time()-t1,1),**st))
        print('Q L%d o p%.2f mult%.2f %s rms %.4f iter0 %.1f bcd %.1f pack %.1f %.0fs'%(L,p,mult,su,st['rms'],st['iter0_s'],st['bcd_sec'],st['pack_s'],time.time()-t00),flush=True)
        del r,H_o; gc.collect(); torch.cuda.empty_cache()
        # attention pass B: produce Xmid = X + quantized o output; capture MLP input H_mlp
        tc0=time.time(); g=None
        for b0 in range(0,N,4):
            b1=min(N,b0+4); xb=X[b0:b1].to(DEV)
            with torch.inference_mode():
                xnorm=D.layer.input_layernorm(xb)
                attn_out,_=D.layer.self_attn(xnorm,position_embeddings=pe,attention_mask=None,cache=None,use_cache=False)
                xmid=(xb+attn_out).to(torch.bfloat16)
                xn2=D.layer.post_attention_layernorm(xmid)
            g=accum_gram(g,xn2); X[b0:b1].copy_(xmid.cpu()); del xb,xnorm,attn_out,xmid,xn2
        H_mlp=finalize_H(g,ntok); del g; torch.cuda.empty_cache()
        cap_mlp_in=time.time()-tc0
        ht_rel_m=None
        if htfile.exists():
            Ht=torch.load(str(htfile),weights_only=False,map_location='cpu')['mlp'].float()
            ht_rel_m=round(float((H_mlp-Ht).norm()/max(Ht.norm(),1e-30)),6); del Ht
        if lam>0:
            Ht2=torch.load(str(htfile),weights_only=False,map_location='cpu')['mlp'].float()
            H_mlp=((1-lam)*H_mlp+lam*Ht2).contiguous(); del Ht2
        # quantize gate, up
        for suffix in ('mlp.gate_proj','mlp.up_proj'):
            key=f'model.layers.{L}.{suffix}'; type_='gate' if 'gate' in suffix else 'up'; p,mult,su=resolve_recipe(recipe,L,type_); t1=time.time()
            r=quantize_113_module(key,H_mlp,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),mult=mult,cap=0.328,p_bal=p,su_mode=su)
            st=r['stats']; assert st['bit_error']==0.0
            layer_rec['matrices'][key]=dict(packed_u4=r['packed_u4'].contiguous(),su=r['su'].half().contiguous(),sv=r['sv'].half().contiguous(),stats=st,p_bal=p,mult=mult,rows=st['rows'],cols=st['cols'])
            D.set_weight('mlp',suffix.split('.')[-1],r['W'])
            log_row(lf,dict(key=key,layer=L,type=type_,gram='Hq_mlp',p_bal=p,mult=mult,hq_ht_rel=ht_rel_m,capture_s=round(cap_mlp_in,1),wall_s=round(time.time()-t1,1),**st))
            print('Q L%d %s p%.2f mult%.2f %s rms %.4f iter0 %.1f bcd %.1f pack %.1f %.0fs'%(L,type_,p,mult,su,st['rms'],st['iter0_s'],st['bcd_sec'],st['pack_s'],time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        # MLP pass A: capture down_proj input (act) with down identity
        tc0=time.time(); g=None
        orig_dn=D.layer.mlp.down_proj; D.layer.mlp.down_proj=torch.nn.Identity()
        for b0 in range(0,N,4):
            b1=min(N,b0+4); xb=X[b0:b1].to(DEV)
            with torch.inference_mode():
                xn2=D.layer.post_attention_layernorm(xb)
                act=D.layer.mlp(xn2)
            g=accum_gram(g,act); del xb,xn2,act
        D.layer.mlp.down_proj=orig_dn
        H_down=finalize_H(g,ntok); del g; torch.cuda.empty_cache()
        cap_down_in=time.time()-tc0
        ht_rel_d=None
        if htfile.exists():
            Ht=torch.load(str(htfile),weights_only=False,map_location='cpu')['down'].float()
            ht_rel_d=round(float((H_down-Ht).norm()/max(Ht.norm(),1e-30)),6); del Ht
        if lam>0:
            Ht2=torch.load(str(htfile),weights_only=False,map_location='cpu')['down'].float()
            H_down=((1-lam)*H_down+lam*Ht2).contiguous(); del Ht2
        key=f'model.layers.{L}.mlp.down_proj'; p,mult,su=resolve_recipe(recipe,L,'down'); t1=time.time()
        r=quantize_113_module(key,H_down,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),mult=mult,cap=0.328,p_bal=p,su_mode=su)
        st=r['stats']; assert st['bit_error']==0.0
        layer_rec['matrices'][key]=dict(packed_u4=r['packed_u4'].contiguous(),su=r['su'].half().contiguous(),sv=r['sv'].half().contiguous(),stats=st,p_bal=p,mult=mult,rows=st['rows'],cols=st['cols'])
        D.set_weight('mlp','down_proj',r['W'])
        log_row(lf,dict(key=key,layer=L,type='down',gram='Hq_down',p_bal=p,mult=mult,hq_ht_rel=ht_rel_d,capture_s=round(cap_down_in,1),wall_s=round(time.time()-t1,1),**st))
        print('Q L%d down p%.2f mult%.2f %s rms %.4f iter0 %.1f bcd %.1f pack %.1f %.0fs'%(L,p,mult,su,st['rms'],st['iter0_s'],st['bcd_sec'],st['pack_s'],time.time()-t00),flush=True)
        del r,H_down; gc.collect(); torch.cuda.empty_cache()
        # MLP pass B: produce Xnext = Xmid + quantized down output
        tc0=time.time()
        for b0 in range(0,N,4):
            b1=min(N,b0+4); xb=X[b0:b1].to(DEV)
            with torch.inference_mode():
                xn2=D.layer.post_attention_layernorm(xb)
                ymlp=D.layer.mlp(xn2)
                xnxt=(xb+ymlp).to(torch.bfloat16)
            X[b0:b1].copy_(xnxt.cpu()); del xb,xn2,ymlp,xnxt
        cap_mlp_out=time.time()-tc0
        # save layer file atomically then state atomically
        tmp=LD/f'layer_{L}.pt.tmp'; torch.save(layer_rec,str(tmp)); os.replace(str(tmp),str(LD/f'layer_{L}.pt'))
        tmpst=LD/'Xq_state.pt.tmp'; torch.save(dict(layer_after=L+1,X=X.contiguous()),str(tmpst)); os.replace(str(tmpst),str(state_path))
        lrec=dict(kind='layer_summary',layer=L,wall_s=round(time.time()-tl0,1),capture_s=round(cap_attn_in+cap_o_in+cap_mlp_in+cap_down_in+cap_mlp_out,1),
                  capture_attn_in=round(cap_attn_in,1),capture_o_in=round(cap_o_in,1),capture_mlp_in=round(cap_mlp_in,1),capture_down_in=round(cap_down_in,1),capture_mlp_out=round(cap_mlp_out,1),
                  hq_ht_rel=dict(attn=ht_rel,o=ht_rel_o,mlp=ht_rel_m,down=ht_rel_d),
                  iter0_s=round(sum(m['stats']['iter0_s'] for m in layer_rec['matrices'].values()),1),
                  bcd_s=round(sum(m['stats']['bcd_sec'] for m in layer_rec['matrices'].values()),1),
                  pack_s=round(sum(m['stats']['pack_s'] for m in layer_rec['matrices'].values()),1),
                  bal_s=round(sum(m['stats']['bal_s'] for m in layer_rec['matrices'].values()),1),
                  ctx_s=round(sum(m['stats']['ctx_s'] for m in layer_rec['matrices'].values()),1),
                  solve_s=round(sum(m['stats']['solve_s'] for m in layer_rec['matrices'].values()),1),
                  mean_rms=round(float(np.mean([m['stats']['rms'] for m in layer_rec['matrices'].values()])),4),
                  max_rms=round(max(m['stats']['rms'] for m in layer_rec['matrices'].values()),4),
                  max_bit_error=max(m['stats']['bit_error'] for m in layer_rec['matrices'].values()))
        log_row(llf,lrec); print('LAYER',L,'done',lrec['wall_s'],'s cap',lrec['capture_s'],'solve',lrec['solve_s'],'meanrms',lrec['mean_rms'],'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); llf.close()
    # assemble checkpoint from layer files
    print('assembling checkpoint...',flush=True)
    luts=build_luts(); icdf_u16=luts['icdf_mag'].astype(np.float16).view(np.uint16)
    icdf_pack=(icdf_u16[0::2].astype(np.uint32)|(icdf_u16[1::2].astype(np.uint32)<<np.uint32(16))).reshape(64)
    from packed75 import signs
    def _st(n):
        z=signs(n); return z.to(torch.int8).cpu() if isinstance(z,torch.Tensor) else torch.from_numpy(z.astype(np.int8)).cpu()
    sign_tabs={str(n):_st(n) for n in (1024,4096,12288)}
    mats={}
    for L in range(36):
        d=torch.load(str(LD/f'layer_{L}.pt'),weights_only=False,map_location='cpu')
        for k,e in d['matrices'].items():
            mats[k]=dict(packed_u4=e['packed_u4'].contiguous(),su=e['su'].half().contiguous(),sv=e['sv'].half().contiguous(),
                         rows=int(e['rows']),cols=int(e['cols']),p_bal=float(e['p_bal']),rms=float(e['stats']['rms']),
                         bit_error=float(e['stats']['bit_error']),damp_star=e['stats']['damp_star'],Delta_star=e['stats']['Delta_star'],
                         mult=float(e.get('mult',1.08)),su_mode=e.get('su_mode','default'))
    assert len(mats)==252,len(mats)
    out=dict(format='WELQ-Trellis-Col256-V2-L14-ICDF-Par-v5',variant='V2-L14-ICDF',L=10,k=4,V=2,Wbits=14,
             blk_in=4096,blk_out=128,mult=float(recipe.get('mult_default',1.08)),bpar=16,passes='P4a',
             p_schedule=json.dumps(recipe,sort_keys=True),recipe=recipe,
             icdf_lut_u32=torch.from_numpy(icdf_pack.copy()).contiguous(),sign_tables=sign_tabs,matrices=mats,seed=42,
             source_grams='full 36-layer sequential propagated H_q replay over exact exp92 TriMix cal256 (128 C4-train + 64 FineWeb-Edu + 64 WT2-train; ZERO LAMBADA); lam=%.2f'%lam,
             su_refit_mode=recipe.get('su_mode','default'),zero_lambada_calibration=True)
    ck=WORK/'welq_col256_v113.pt'; t_save=time.time(); torch.save(out,str(ck)); save_s=time.time()-t_save
    payload=sum(int(e['packed_u4'].numel()*4) for e in mats.values())
    scales=sum(int(e['su'].numel()*2+e['sv'].numel()*2) for e in mats.values()); lut_bytes=int(out['icdf_lut_u32'].numel()*4)
    signs_bytes=sum(int(v.numel()) for v in sign_tabs.values()); fsize=os.path.getsize(str(ck)); tot_params=sum(e['rows']*e['cols'] for e in mats.values())
    rows=[json.loads(l) for l in open(RES/'full252_113.jsonl') if l.strip()]
    last={}
    for r in rows:
        if 'key' in r: last[r['key']]=r
    assert len(last)==252,len(last)
    lrows=[json.loads(l) for l in open(RES/'step1_layers113.jsonl') if l.strip()]
    llast={}
    for r in lrows:
        if r.get('kind')=='layer_summary': llast[r['layer']]=r
    assert len(llast)==36,len(llast)
    acct=dict(n_matrices=len(mats),total_params=tot_params,payload_bytes=payload,scale_bytes=scales,lut_bytes=lut_bytes,sign_bytes=signs_bytes,
              linear_payload_bytes=payload+scales+lut_bytes,file_bytes=int(fsize),bpw_linear=(payload+scales+lut_bytes)*8/tot_params,bpw_file=fsize*8/tot_params,
              nominal_2p00630_bytes=int(round(tot_params*2.00630/8)),capture_s=round(sum(r['capture_s'] for r in llast.values()),1),
              iter0_s=round(sum(r['iter0_s'] for r in last.values()),1),bcd_s=round(sum(r['bcd_sec'] for r in last.values()),1),
              pack_s=round(sum(r['pack_s'] for r in last.values()),1),bal_s=round(sum(r['bal_s'] for r in last.values()),1),
              ctx_s=round(sum(r['ctx_s'] for r in last.values()),1),solve_sum_s=round(sum(r['solve_s'] for r in last.values()),1),
              save_s=round(save_s,1),wall_total_s=round(time.time()-t00,1),max_rms=max(r['rms'] for r in last.values()),
              mean_rms=round(float(np.mean([r['rms'] for r in last.values()])),4),max_bit_error=max(r['bit_error'] for r in last.values()),
              n_over_33p5=int(sum(r['rms']>0.335 for r in last.values())),n_over_35=int(sum(r['rms']>0.35 for r in last.values())),
              refit_accept_count=int(sum(bool(r['refit_accept']) for r in last.values())),recipe=recipe,
              zero_lambada_calibration=True)
    acct['overhead_s']=round(acct['solve_sum_s']-acct['iter0_s']-acct['bcd_s']-acct['pack_s']-acct['bal_s']-acct['ctx_s'],1)
    open(RES/'acct113.jsonl','w').write(json.dumps(dict(kind='acct',**acct))+'\n')
    print('SEQUENTIAL113 DONE',acct,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
