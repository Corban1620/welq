"""exp111 Step0: p-schedule pre-flight (V2-L14-ICDF Col256 recipe P4a B16 mult1.08) on L0.q/L1.q/L1.v/L7.v."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from diag73 import get_w, SRC, DEV
from fastcore.quantize import top8_of, sq_full_bulk
from quant111 import quantize_111_module
WORK=Path('../exp_opt111/work'); RES=Path('../exp_opt111/results')
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
P4a=(0.45,0.20,0.08,0.03)
# (module name, key, layer, gram key in grams92/full, eval gram key, p_sched)
JOBS=[('L0.q',0,'attn0','attn',[('p0.65',0.65),('p1.0',1.0)]),
      ('L1.q',1,'attn1','attn',[('p0.65',0.65),('p1.0',1.0)]),
      ('L1.v',1,'attn1','attn',[('p0.65',0.65),('p1.0',1.0)]),
      ('L7.v',7,'mlp7','attn',[('p0.65',0.65),('p0.85',0.85)])]
KEYS={'L0.q':'model.layers.0.self_attn.q_proj','L1.q':'model.layers.1.self_attn.q_proj','L1.v':'model.layers.1.self_attn.v_proj','L7.v':'model.layers.7.self_attn.v_proj'}
def main():
    t00=time.time()
    lf=open(RES/'step0_111.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    ev={'WT2':torch.load('../exp_opt90/work/grams90/evalWT2.pt',weights_only=False),
        'C4':torch.load('../exp_opt90/work/grams90/evalC4.pt',weights_only=False),
        'OOD3':torch.load('../exp_opt91/work/grams91/evalOOD3.pt',weights_only=False)}
    tops={}; exl={}
    def metrics(key,gk,W,Whf):
        out={}
        if key not in exl:
            Wx=get_w(EXL3HF,key).float(); exl[key]={}
            for tag,H in ev.items():
                if (tag,gk) not in tops: tops[(tag,gk)]=top8_of(H[gk])
                exl[key][tag]=sq_full_bulk(Whf,Wx,H[gk],tops[(tag,gk)])[0]
            del Wx; gc.collect()
        for tag,H in ev.items():
            if (tag,gk) not in tops: tops[(tag,gk)]=top8_of(H[gk])
            wf=sq_full_bulk(Whf,W,H[gk],tops[(tag,gk)])[0]
            out[f'delta_{tag}']=round(wf-exl[key][tag],3); out[f'sqnr_{tag}']=round(wf,3)
        out['mean3']=round((out['delta_WT2']+out['delta_C4']+out['delta_OOD3'])/3,3)
        return out
    cache={}
    res={}
    for mod,L,egk,gkey,pruns in JOBS:
        key=KEYS[mod]
        if L not in cache:
            G=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
            cache[L]=G
        Hraw=cache[L][gkey]
        Whf=get_w(SRC,key).float()
        for lab,p in pruns:
            r=quantize_111_module(key,Hraw,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=P4a,mult=1.08,cap=0.328,p_bal=p)
            m=metrics(key,egk,r['W'].float(),Whf)
            rec=dict(kind='p_check',module=mod,label=lab,p=p,key=key,Hraw_gram=gkey,
                     eval_gram=egk,
                     eval_gram_note=('exact' if mod!='L7.v' else 'proxy: L7 attn eval gram not cached; using mlp7 H_eval'),
                     **m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],bit_error=r['stats']['bit_error'],
                     iter0_s=r['stats']['iter0_s'],bcd_s=r['stats']['bcd_sec'],pack_s=r['stats']['pack_s'],solve_s=r['stats']['solve_s'],
                     iter0_rms=r['stats']['iter0_rms'],damp_star=r['stats']['damp_star'],Delta_star=r['stats']['Delta_star'])
            log(rec)
            res[(mod,lab)]=rec
            del r; gc.collect(); torch.cuda.empty_cache()
        del cache[L]; cache={}; gc.collect(); torch.cuda.empty_cache()
    # schedule decision
    sched_lab={'L0.q':'p1.0','L1.q':'p1.0','L1.v':'p1.0','L7.v':'p0.85'}
    base=[res[(m,'p0.65')]['mean3'] for m in ['L0.q','L1.q','L1.v','L7.v']]
    sch=[res[(m,sched_lab[m])]['mean3'] for m in ['L0.q','L1.q','L1.v','L7.v']]
    avg_b=sum(base)/len(base); avg_s=sum(sch)/len(sch)
    # per-module worst degradation and average; rule: not degrade mean3 by > 0.15 dB vs p=0.65 on those 4 modules
    degrade_avg=avg_b-avg_s
    per={m: round(res[(m,'p0.65')]['mean3']-res[(m,sched_lab[m])]['mean3'],3) for m in sched_lab}
    use_sched=bool(degrade_avg<=0.15)
    log(dict(kind='decision',avg_p65=round(avg_b,3),avg_sched=round(avg_s,3),degrade_avg=round(degrade_avg,3),per_module_degrade=per,
             threshold_db=0.15,use_schedule=use_sched,
             schedule=('p=1.0 L0-5 q/k/v/o; p=0.85 L6-11 q/k/v/o; p=0.65 L12-35 attn + all gate/up/down' if use_sched else 'uniform p=0.65')))
    lf.close(); print('STEP0_111 DONE %.0fs'%(time.time()-t00),'use_sched',use_sched,flush=True)
if __name__=='__main__': main()
