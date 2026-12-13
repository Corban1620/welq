"""exp91 Step2: M_C4 / M_StrictOOD / M_Mix (p0.75) then M_p65 on winner; 3-domain metrics vs EXL3."""
import sys,os,json,time,gc,torch,statistics
sys.path[:0]=['../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import get_w, SRC, DEV
from quant_core91 import quantize_sphere8, bal_H, top8_of, sq_full_bulk
from pathlib import Path
WORK=Path('../exp_opt91/work'); RES=Path('../exp_opt91/results'); GD=WORK/'grams91'
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0'),('model.layers.1.self_attn.q_proj','attn1'),
      ('model.layers.1.self_attn.k_proj','attn1'),('model.layers.1.mlp.gate_proj','mlp1'),
      ('model.layers.2.mlp.gate_proj','mlp2'),('model.layers.1.mlp.down_proj','down1'),
      ('model.layers.16.self_attn.o_proj','o16'),('model.layers.21.self_attn.v_proj','attn21'),
      ('model.layers.7.mlp.up_proj','mlp7'),('model.layers.35.mlp.down_proj','down35')]
def mixavg(A,B): return {k:(A[k].float()+B[k].float())/2 for k in A}
def main():
    t00=time.time()
    calC4_256=torch.load('../exp_opt90/work/grams90/calC4_256.pt',weights_only=False)
    c128=torch.load(str(GD/'calC4_128.pt'),weights_only=False)
    f128=torch.load(str(GD/'calFWE_128.pt'),weights_only=False)
    w128=torch.load(str(GD/'calWT2_128.pt'),weights_only=False)
    ev={'WT2':torch.load('../exp_opt90/work/grams90/evalWT2.pt',weights_only=False),
        'C4':torch.load('../exp_opt90/work/grams90/evalC4.pt',weights_only=False),
        'OOD3':torch.load(str(GD/'evalOOD3.pt'),weights_only=False)}
    grams={'M_C4':calC4_256,'M_StrictOOD':mixavg(c128,f128),'M_Mix':mixavg(c128,w128)}
    tops={}; exl={}
    def metrics(Whf,W,key,gk):
        out={}
        Wx=None
        if key not in exl:
            Wx=get_w(EXL3HF,key).float(); exl[key]={}
            for tag,H in ev.items():
                if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[ gk])
                xf,xb=sq_full_bulk(Whf,Wx,H[gk],tops[(gk,tag)]); exl[key][tag]=(xf,xb)
            del Wx; gc.collect()
        for tag,H in ev.items():
            if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
            wf,wb=sq_full_bulk(Whf,W,H[gk],tops[(gk,tag)]); xf,xb=exl[key][tag]
            out[f'delta_{tag}']=round(wf-xf,3); out[f'delta_{tag}_bulk']=round(wb-xb,3)
        return out
    lf=open(RES/'bakeoff91.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'bakeoff91.jsonl')} if (RES/'bakeoff91.jsonl').exists() else set()
    def run_cfg(run,Hcal,p):
        for key,gk in MODS:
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
    for run in ['M_C4','M_StrictOOD','M_Mix']:
        run_cfg(run,grams[run],0.75)
    # winner of StrictOOD vs Mix by 3-domain mean delta -> M_p65
    rows=[json.loads(l) for l in open(RES/'bakeoff91.jsonl')]
    def mean3(run):
        rs=[r for r in rows if r['run']==run]
        return statistics.mean((r['delta_WT2']+r['delta_C4']+r['delta_OOD3'])/3 for r in rs) if rs else -9e9
    winnerrun='M_StrictOOD' if mean3('M_StrictOOD')>=mean3('M_Mix') else 'M_Mix'
    print('p65 base winner',winnerrun,round(mean3('M_StrictOOD'),3),round(mean3('M_Mix'),3),flush=True)
    run_cfg('M_p65',grams[winnerrun],0.65)
    lf.close(); print('BAKEOFF91 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
