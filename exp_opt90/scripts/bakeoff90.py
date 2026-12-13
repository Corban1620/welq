"""exp90 Part B: C0-C3 (10 mods) + C4-cal512 (4 mods) Sphere8 on cal256_C4train; metrics on H_eval_WT2 & H_eval_C4 vs EXL3."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import get_w, SRC, DEV
from quant_core90 import quantize_sphere8, bal_H, top8_of, sq_full_bulk, rms_rel
from pathlib import Path
WORK=Path('../exp_opt90/work'); RES=Path('../exp_opt90/results'); GD=WORK/'grams90'
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
MODS=[('model.layers.0.self_attn.q_proj','attn0'),('model.layers.1.self_attn.q_proj','attn1'),
      ('model.layers.1.self_attn.k_proj','attn1'),('model.layers.1.mlp.gate_proj','mlp1'),
      ('model.layers.2.mlp.gate_proj','mlp2'),('model.layers.1.mlp.down_proj','down1'),
      ('model.layers.16.self_attn.o_proj','o16'),('model.layers.21.self_attn.v_proj','attn21'),
      ('model.layers.7.mlp.up_proj','mlp7'),('model.layers.35.mlp.down_proj','down35')]
C4MODS={'model.layers.1.mlp.down_proj','model.layers.16.self_attn.o_proj','model.layers.21.self_attn.v_proj','model.layers.35.mlp.down_proj'}
P4A=(0.45,0.20,0.08,0.03); GENTLE=(0.60,0.30,0.15,0.08)
CFGS={'C0':dict(p=0.75,cap=0.328,rlim=0.335,gammas=P4A),
      'C1':dict(p=0.85,cap=0.328,rlim=0.335,gammas=P4A),
      'C2':dict(p=0.75,cap=0.328,rlim=0.335,gammas=GENTLE),
      'C3':dict(p=0.75,cap=0.312,rlim=0.318,gammas=GENTLE)}
def main():
    t00=time.time()
    calC=torch.load(str(GD/'calC4_256.pt'),weights_only=False)
    calX=torch.load(str(GD/'calC4_extra256.pt'),weights_only=False)
    evC=torch.load(str(GD/'evalC4.pt'),weights_only=False)
    evW=torch.load(str(GD/'evalWT2.pt'),weights_only=False)
    cal512={k:(calC[k].float()+calX[k].float())/2 for k in calX}
    tops={}; exl={}
    def metrics(Whf,W,key,gk):
        for tag,H in (('W',evW[gk]),('C',evC[gk])):
            if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H)
        swf,swb=sq_full_bulk(Whf,W,evW[gk],tops[(gk,'W')])
        scf,scb=sq_full_bulk(Whf,W,evC[gk],tops[(gk,'C')])
        ek=(key,)
        if ek not in exl:
            Wx=get_w(EXL3HF,key).float()
            xwf,xwb=sq_full_bulk(Whf,Wx,evW[gk],tops[(gk,'W')])
            xcf,xcb=sq_full_bulk(Whf,Wx,evC[gk],tops[(gk,'C')])
            exl[ek]=(xwf,xwb,xcf,xcb); del Wx; gc.collect()
        xwf,xwb,xcf,xcb=exl[ek]
        return dict(delta_WT2=round(swf-xwf,3),delta_WT2_bulk=round(swb-xwb,3),
                    delta_C4=round(scf-xcf,3),delta_C4_bulk=round(scb-xcb,3),
                    welq_WT2=round(swf,3),welq_C4=round(scf,3))
    lf=open(RES/'bakeoff90.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'bakeoff90.jsonl')} if (RES/'bakeoff90.jsonl').exists() else set()
    for key,gk in MODS:
        Whf=get_w(SRC,key).float()
        jobs=list(CFGS.items())
        if key in C4MODS: jobs.append(('C4cal512',dict(p=0.75,cap=0.328,rlim=0.335,gammas=P4A)))
        for run,cfg in jobs:
            if (key,run) in done: continue
            Hcal=cal512[gk] if run=='C4cal512' else calC[gk]
            r=quantize_sphere8(key,bal_H(Hcal,cfg['p']),Hcal_raw=Hcal,blk_in=4096,blk_out=128,
                               cap=cfg['cap'],rlim_fixed=cfg['rlim'],gammas=cfg['gammas'])
            m=metrics(Whf,r['W'],key,gk)
            rec=dict(key=key,run=run,**cfg,**m,rms=r['stats']['rms'],maxd=r['stats']['maxd'],
                     parity=r['stats']['parity'],bit_error=r['stats']['bit_error'],bcd_sec=r['stats']['bcd_sec'],
                     iter0_s=r['stats']['iter0_s'],pack_s=r['stats'].get('pack_s'))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key.split('.')[2],key.split('.')[-1],run,'dWT2',m['delta_WT2'],'dC4',m['delta_C4'],'rms',rec['rms'],'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        del Whf; gc.collect()
    lf.close(); print('BAKEOFF90 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
