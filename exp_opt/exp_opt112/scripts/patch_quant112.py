"""exp112 Step A.2: quantize S1_Dbest24 and S2_flagged24 on propagated H_q (model_v111 TriMix cal256; zero LAMBADA)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from quant111 import quantize_111_module
WORK=Path('../exp_opt112/work'); RES=Path('../exp_opt112/results'); HQ=WORK/'hq112'; QD=WORK/'patches112'/'quant'
S1=[(f'model.layers.{L}.self_attn.v_proj',0.75) for L in range(6,12)]+[(f'model.layers.{L}.mlp.up_proj',0.75) for L in range(6,24)]
S2=[(f'model.layers.{L}.mlp.gate_proj',0.75) for L in range(12,36)]
PATCHES={'S1_Dbest24':S1,'S2_flagged24':S2,'S3_combo48':S1+S2}
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def gram_for(key):
    L=int(key.split('.')[2])
    if 'gate_proj' in key or 'up_proj' in key: return HQ/f'gate_L{L}.pt'
    if 'v_proj' in key: return HQ/f'v_L{L}.pt'
    raise ValueError(key)
def main():
    t00=time.time(); QD.mkdir(parents=True,exist_ok=True)
    done={}
    if (RES/'patch_quant112.jsonl').exists():
        for l in open(RES/'patch_quant112.jsonl'):
            if l.strip():
                r=json.loads(l)
                if r.get('kind')=='patch_matrix': done[(r['key'],r['p_bal'])]=r
    lf=open(RES/'patch_quant112.jsonl','a')
    uniq={}
    for pn,spec in PATCHES.items():
        for k,p in spec: uniq[(k,p)]=pn
    for (key,p),pn in uniq.items():
        if (key,p) in done: continue
        tag=tag_of(key); fn=QD/f'{tag}_p{p}.pt'
        if not fn.exists():
            Hq=torch.load(str(gram_for(key)),weights_only=False,map_location='cpu')
            t1=time.time()
            r=quantize_111_module(key,Hq,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),mult=1.08,cap=0.328,p_bal=p)
            torch.save(dict(key=key,p_bal=p,packed_u4=r['packed_u4'].clone(),su=r['su'],sv=r['sv'],stats=r['stats'],W=r['W'],Delta_star=r['stats']['Delta_star']),str(fn))
            del r,Hq; gc.collect(); torch.cuda.empty_cache()
        else:
            d=torch.load(str(fn),weights_only=False,map_location='cpu'); st=d['stats']; t1=time.time()
        d=torch.load(str(fn),weights_only=False,map_location='cpu'); st=d['stats']
        assert st['bit_error']==0.0,(key,st['bit_error'])
        rec=dict(kind='patch_matrix',key=key,module_tag=tag,p_bal=p,first_patch=pn,rows=st['rows'],cols=st['cols'],
                 rms=st['rms'],maxd=st['maxd'],bit_error=st['bit_error'],iter0_s=st['iter0_s'],bcd_s=st['bcd_sec'],pack_s=st['pack_s'],
                 solve_s=st['solve_s'],iter0_rms=st['iter0_rms'],damp_star=st['damp_star'],Delta_star=st['Delta_star'],refit_accept=st['refit_accept'],rlim_used=st['rlim_used'])
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print('PQ',key,'p',p,'rms',st['rms'],'iter0',st['iter0_s'],'bcd',st['bcd_sec'],'solve',st['solve_s'],'%.0fs'%(time.time()-t00),flush=True)
        del d; gc.collect()
    lf.close()
    print('PATCH_QUANT112 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
