"""exp110 generic quality runner: reads job list JSON, executes missing quantize_110_module runs with metrics, appends step3_110.jsonl."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from diag73 import get_w, SRC, DEV
from fastcore.quantize import top8_of, sq_full_bulk
from quant110 import quantize_110_module
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS={"L0.q":('model.layers.0.self_attn.q_proj','attn0','attn',0),
      "L1.q":('model.layers.1.self_attn.q_proj','attn1','attn',1),
      "L1.gate":('model.layers.1.mlp.gate_proj','mlp1','mlp',1),
      "L1.down":('model.layers.1.mlp.down_proj','down1','down',1),
      "L21.v":('model.layers.21.self_attn.v_proj','attn21','attn',21),
      "L35.down":('model.layers.35.mlp.down_proj','down35','down',35)}
def main():
    jobs=json.load(open(sys.argv[1]))
    t00=time.time()
    if len(sys.argv)>2 and sys.argv[2]=='--records':
        # records entries are pre-computed rows (e.g., micro-sweep merged from another jsonl)
        lf=open('../exp_opt110/results/step3_110.jsonl','a')
        done={(json.loads(l)['module'],json.loads(l)['run']) for l in open('../exp_opt110/results/step3_110.jsonl')} if Path('../exp_opt110/results/step3_110.jsonl').exists() else set()
        for r in jobs:
            if (r['module'],r['run']) in done: continue
            lf.write(json.dumps(r)+'\n'); lf.flush()
        lf.close(); return
    lf=open('../exp_opt110/results/step3_110.jsonl','a')
    done={(json.loads(l)['module'],json.loads(l)['run']) for l in open('../exp_opt110/results/step3_110.jsonl')} if Path('../exp_opt110/results/step3_110.jsonl').exists() else set()
    ev={'WT2':torch.load('../exp_opt90/work/grams90/evalWT2.pt',weights_only=False),
        'C4':torch.load('../exp_opt90/work/grams90/evalC4.pt',weights_only=False),
        'OOD3':torch.load('../exp_opt91/work/grams91/evalOOD3.pt',weights_only=False)}
    tops={}; exl={}; whf_c={}; cache={}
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
    for job in jobs:
        mod=job['module']; run=job['run']
        if (mod,run) in done: continue
        key,gk,fam,L=MODS[mod]
        variant=job['variant']; kw=job['kw']
        if L not in cache: cache[L]=torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False)
        Hraw=cache[L][fam]
        if key not in whf_c: whf_c[key]=get_w(SRC,key).float()
        Whf=whf_c[key]
        t0=time.time()
        rec_base=dict(module=mod,key=key,gk=gk,run=run,variant=variant,bpar=kw.get('bpar'),passes=job.get('passes','P4a'),mult=kw.get('mult',1.04))
        try:
            r=quantize_110_module(key,Hraw,variant,**kw)
        except Exception as e:
            lf.write(json.dumps(dict(**rec_base,error=str(e)))+'\n'); lf.flush()
            print('FAIL',run,mod,e,flush=True); gc.collect(); torch.cuda.empty_cache(); continue
        m=metrics(Whf,r['W'].float(),key,gk)
        mi=metrics(Whf,r['W_iter0'].float(),key,gk)
        rec=dict(**rec_base,**m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],bcd_s=r['stats']['bcd_sec'],
                 iter0_s=r['stats']['iter0_s'],iter0_rms=r['stats']['iter0_rms'],damp_star=r['stats']['damp_star'],Delta_star=r['stats']['Delta_star'],
                 bit_error=r['stats']['bit_error'],parity=r['stats']['parity'],solve_s=r['stats']['solve_s'],refit_accept=r['stats'].get('refit_accept'),
                 iter0_mean3=mi['mean3'],bcd_gain=round(m['mean3']-mi['mean3'],3),wall_s=round(time.time()-t0,1))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
        del r; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('RUNNER110 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
