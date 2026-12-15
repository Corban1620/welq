"""exp113 Step0b: test tiny H_seq blend lam=0.2 (0.8*Hq + 0.2*Ht) on the 4 probe matrices at best p/mult."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from layerlib113 import ShardReader
from quant113 import quantize_113_module
from fastcore.quantize import top8_of, sq_full_bulk, rms_rel
from diag73 import SRC, DEV
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results'); EG=WORK/'eval_grams113'; HQ=WORK/'hq113'
MATS=[('L18.v','model.layers.18.18.self_attn.v_proj','L18.attn')]  # fixed below
MATS=[('L18.v','model.layers.18.self_attn.v_proj','L18.attn'),
      ('L18.up','model.layers.18.mlp.up_proj','L18.mlp'),
      ('L28.v','model.layers.28.self_attn.v_proj','L28.attn'),
      ('L28.gate','model.layers.28.mlp.gate_proj','L28.mlp')]
def gram_pair(label):
    if label=='L18.v': return ('../exp_opt92/work/grams92/full/L18.pt','attn',HQ/'L18_attn.pt')
    if label=='L18.up': return ('../exp_opt92/work/grams92/full/L18.pt','mlp',HQ/'L18_mlp.pt')
    if label=='L28.v': return ('../exp_opt92/work/grams92/full/L28.pt','attn',HQ/'L28_attn.pt')
    if label=='L28.gate': return ('../exp_opt92/work/grams92/full/L28.pt','mlp',HQ/'L28_mlp.pt')
def norm_ratio(Whf,W,H):
    Wg=W.float().to(DEV); Hg=H.float().to(DEV); Whg=Whf.float().to(DEV)
    return math.sqrt(float((Wg*(Wg@Hg)).sum())/max(float((Whg*(Whg@Hg)).sum()),1e-30))
def main():
    t00=time.time(); rd=ShardReader(SRC)
    Hev={b:torch.load(str(EG/f'{b}.pt'),weights_only=False,map_location='cpu') for b in ['WT2','C4','OOD3']}
    tops={}
    for label,key,egk in MATS:
        for b in ['WT2','C4','OOD3']: tops[(label,b)]=top8_of(Hev[b][egk].float().contiguous())
    exsq={}
    Whfs={}; Hts={}; Hqs={}
    for label,key,egk in MATS:
        Whf=rd.get(key+'.weight').float().contiguous(); Whfs[label]=Whf
        gtfile,gtkey,hq=gram_pair(label)
        Hts[label]=torch.load(gtfile,weights_only=False,map_location='cpu')[gtkey].float().contiguous()
        Hqs[label]=torch.load(str(hq),weights_only=False,map_location='cpu').float().contiguous()
        Wex=ShardReader('../exp_opt89/work/model_exl3_hf').get(key+'.weight').float().contiguous()
        for b in ['WT2','C4','OOD3']:
            sf,_=sq_full_bulk(Whf,Wex,Hev[b][egk].float(),tops[(label,b)]); exsq[(label,b)]=sf
    lf=open(RES/'step0_blend113.jsonl','w')
    MODES=['default','ridge','blend05','var']
    for label,key,egk in MATS:
        Whf=Whfs[label]; Ht=Hts[label]; Hq=Hqs[label]
        for lam in (0.2,0.5):
            Hraw=((1-lam)*Hq+lam*Ht).contiguous()
            for p,mult in [(0.80,1.04),(0.80,1.08),(0.65,1.08)]:
                t1=time.time()
                r=quantize_113_module(key,Hraw,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),mult=mult,cap=0.328,p_bal=p,su_mode='default',return_su_modes=MODES)
                assert r['stats']['bit_error']==0.0
                for mode in MODES:
                    md=r['su_modes'][mode]; W=md['W']; ms=md['stats']
                    d={}
                    for b in ['WT2','C4','OOD3']:
                        sf,_=sq_full_bulk(Whf,W,Hev[b][egk].float(),tops[(label,b)])
                        d[f'delta_{b}']=round(sf-exsq[(label,b)],4); d[f'sqnr_{b}']=round(sf,4)
                    mean3=round((d['delta_WT2']+d['delta_C4']+d['delta_OOD3'])/3,4)
                    rec=dict(kind='blend_ablation',matrix=label,key=key,Hsrc=f'blend_lam{lam}',lam=lam,p=p,mult=mult,su_mode=mode,
                             bit_error=r['stats']['bit_error'],rms_pct=round(ms['rms']*100,4),maxd=ms['maxd'],**d,mean3=mean3,
                             norm_ratio_ht=round(norm_ratio(Whf,W,Ht),6),norm_ratio_hq=round(norm_ratio(Whf,W,Hq),6),
                             su_fallback=ms.get('su_fallback',False),wall_s=round(time.time()-t1,1))
                    lf.write(json.dumps(rec)+'\n'); lf.flush()
                print('BLEND',label,'lam',lam,'p',p,'mult',mult,'default rms',round(r['su_modes']['default']['stats']['rms']*100,2),'%.0fs'%(time.time()-t00),flush=True)
                del r; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('STEP0_BLEND DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
