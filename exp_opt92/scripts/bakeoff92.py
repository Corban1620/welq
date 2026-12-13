"""exp92 Step2: p-sweep on M_Mix {0.65,0.55,0.45,(0.35 cond)}; winner p* on M_StrictOOD & M_TriMix; 2048-ctx check on winning mix (4 tail mods)."""
import sys,os,json,time,gc,torch,statistics
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import get_w, SRC, DEV
from quant_core92 import quantize_sphere8, bal_H, top8_of, sq_full_bulk
from pathlib import Path
WORK=Path('../exp_opt92/work'); RES=Path('../exp_opt92/results'); GD=WORK/'grams92'
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0'),('model.layers.1.self_attn.q_proj','attn1'),
      ('model.layers.1.self_attn.k_proj','attn1'),('model.layers.1.mlp.gate_proj','mlp1'),
      ('model.layers.2.mlp.gate_proj','mlp2'),('model.layers.1.mlp.down_proj','down1'),
      ('model.layers.16.self_attn.o_proj','o16'),('model.layers.21.self_attn.v_proj','attn21'),
      ('model.layers.7.mlp.up_proj','mlp7'),('model.layers.35.mlp.down_proj','down35')]
TAIL4={'model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.35.mlp.down_proj'}
def main():
    t00=time.time()
    g91=Path('../exp_opt91/work/grams91')
    c128=torch.load(str(g91/'calC4_128.pt'),weights_only=False)
    f128=torch.load(str(g91/'calFWE_128.pt'),weights_only=False)
    w128=torch.load(str(g91/'calWT2_128.pt'),weights_only=False)
    f64=torch.load(str(GD/'calFWE_64.pt'),weights_only=False)
    w64=torch.load(str(GD/'calWT2_64.pt'),weights_only=False)
    mix2048=torch.load(str(GD/'calMix_2048ctx.pt'),weights_only=False)
    def avg(*ds_w):
        keys=ds_w[0][0].keys()
        return {k:sum(d[k].float()*w for d,w in ds_w)/sum(w for _,w in ds_w) for k in keys}
    gramsMix=avg((c128,0.5),(w128,0.5))
    gramsStrict=avg((c128,0.5),(f128,0.5))
    gramsTri=avg((c128,0.5),(f64,0.25),(w64,0.25))
    ev={'WT2':torch.load('../exp_opt90/work/grams90/evalWT2.pt',weights_only=False),
        'C4':torch.load('../exp_opt90/work/grams90/evalC4.pt',weights_only=False),
        'OOD3':torch.load(str(g91/'evalOOD3.pt'),weights_only=False)}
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
        return out
    lf=open(RES/'bakeoff92.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'bakeoff92.jsonl')} if (RES/'bakeoff92.jsonl').exists() else set()
    def run_cfg(run,Hcal,p,mods=MODS):
        for key,gk in mods:
            if (key,run) in done: continue
            Whf=get_w(SRC,key).float()
            r=quantize_sphere8(key,bal_H(Hcal[gk],p),Hcal_raw=Hcal[gk],blk_in=4096,blk_out=128,
                               cap=0.328,rlim_fixed=0.335)
            m=metrics(Whf,r['W'],key,gk)
            rec=dict(key=key,run=run,p=p,**m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],
                     parity=r['stats']['parity'],bit_error=r['stats']['bit_error'],bcd_sec=r['stats']['bcd_sec'],
                     iter0_s=r['stats']['iter0_s'],pack_s=r['stats'].get('pack_s'))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key.split('.')[2],key.split('.')[-1],run,'dW',m['delta_WT2'],'dC4',m['delta_C4'],'dO3',m['delta_OOD3'],'%.0fs'%(time.time()-t00),flush=True)
            del r,Whf; gc.collect(); torch.cuda.empty_cache()
    def mean3(run):
        rows=[json.loads(l) for l in open(RES/'bakeoff92.jsonl')]
        rs=[r for r in rows if r['run']==run]
        return statistics.mean((r['delta_WT2']+r['delta_C4']+r['delta_OOD3'])/3 for r in rs) if rs else -9e9
    for p in (0.65,0.55,0.45):
        run_cfg(f'M_Mix_p{p}',gramsMix,p)
    if mean3('M_Mix_p0.45')>mean3('M_Mix_p0.55'):
        run_cfg('M_Mix_p0.35',gramsMix,0.35)
    cand=[(f'M_Mix_p{p}',mean3(f'M_Mix_p{p}')) for p in (0.65,0.55,0.45) if mean3(f'M_Mix_p{p}')>-9e8]
    if mean3('M_Mix_p0.35')>-9e8: cand.append(('M_Mix_p0.35',mean3('M_Mix_p0.35')))
    pstar_run=max(cand,key=lambda x:x[1])[0]; pstar=float(pstar_run.split('_p')[1])
    print('p* =',pstar,'from',pstar_run,cand,flush=True)
    run_cfg(f'M_StrictOOD_p{pstar}',gramsStrict,pstar)
    run_cfg(f'M_TriMix_p{pstar}',gramsTri,pstar)
    # 2048-ctx check on winning mix (M_Mix proportions at 2048) for 4 tail modules at p*
    tailmods=[(k,g) for k,g in MODS if k in TAIL4]
    run_cfg(f'M_Mix2048_p{pstar}',mix2048,pstar,mods=tailmods)
    lf.close(); print('BAKEOFF92 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
