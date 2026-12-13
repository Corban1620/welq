"""exp92 Stage2: quantize all 252 with TriMix grams p0.65 core92 (GPU encode), packed92 cache per module."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from quant_core92 import quantize_sphere8, bal_H
from pathlib import Path
WORK=Path('../exp_opt92/work'); RES=Path('../exp_opt92/results'); PK=WORK/'packed92'; FD=WORK/'grams92'/'full'
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def main():
    t00=time.time(); PK.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'quant92.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'quant92.jsonl')} if (RES/'quant92.jsonl').exists() else set()
    cap_total=816.8
    for L in range(36):
        keys=[f'model.layers.{L}.self_attn.q_proj',f'model.layers.{L}.self_attn.k_proj',f'model.layers.{L}.self_attn.v_proj',
              f'model.layers.{L}.self_attn.o_proj',f'model.layers.{L}.mlp.gate_proj',f'model.layers.{L}.mlp.up_proj',f'model.layers.{L}.mlp.down_proj']
        if all(k in done for k in keys): continue
        G=torch.load(str(FD/f'L{L}.pt'),weights_only=False)
        for key in keys:
            if key in done: continue
            cf=PK/f'{tag_of(key)}.pt'
            gk='attn' if ('q_proj' in key or 'k_proj' in key or 'v_proj' in key) else ('o' if 'o_proj' in key else ('mlp' if ('gate' in key or 'up' in key) else 'down'))
            Hraw=G[gk]
            r=quantize_sphere8(key,bal_H(Hraw,0.65),Hcal_raw=Hraw,blk_in=4096,blk_out=128,rlim_mode='step2')
            torch.save(dict(packed=r['packed'],stats=r['stats']),str(cf))
            rec=dict(key=key,run='Step2_v92',p=0.65,G=8,blk_in=4096,blk_out=128,capture_s=round(cap_total/252,2),**r['stats'])
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'rms',r['stats']['rms'],'bcd',r['stats']['bcd_sec'],'pack',round(r['stats'].get('pack_s',0),1),'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        del G; gc.collect()
    lf.close(); print('QUANT92 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
