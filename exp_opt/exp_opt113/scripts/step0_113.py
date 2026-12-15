"""exp113 Step0 forensic preflight: per-matrix baselines v111/v95/EXL3 + 2x2x2 ablation (H_q vs H_t, p 0.65/0.80, mult 1.04/1.08) + post-BCD su_eff modes on L18.v/L18.up/L28.v/L28.gate."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from layerlib113 import ShardReader
from quant113 import quantize_113_module
from fastcore.quantize import top8_of, sq_full_bulk, rms_rel
from diag73 import SRC, DEV
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results'); EG=WORK/'eval_grams113'; HQ=WORK/'hq113'
M111=Path('../exp_opt111/work/model_v111'); M95=Path('../exp_opt95/work/model_v95'); MEX=Path('../exp_opt89/work/model_exl3_hf')
MATS=[('L18.v','model.layers.18.self_attn.v_proj','18attn','L18.attn'),
      ('L18.up','model.layers.18.mlp.up_proj','18mlp','L18.mlp'),
      ('L28.v','model.layers.28.self_attn.v_proj','28attn','L28.attn'),
      ('L28.gate','model.layers.28.mlp.gate_proj','28mlp','L28.mlp')]
# mapping label -> (Ht exp92 gram file/key, Hq captured file)
def gram_pair(label):
    if label=='L18.v': return ('../exp_opt92/work/grams92/full/L18.pt','attn',HQ/'L18_attn.pt')
    if label=='L18.up': return ('../exp_opt92/work/grams92/full/L18.pt','mlp',HQ/'L18_mlp.pt')
    if label=='L28.v': return ('../exp_opt92/work/grams92/full/L28.pt','attn',HQ/'L28_attn.pt')
    if label=='L28.gate': return ('../exp_opt92/work/grams92/full/L28.pt','mlp',HQ/'L28_mlp.pt')
    raise KeyError(label)
def norm_ratio(Whf,W,H):
    Wg=W.float().to(DEV); Hg=H.float().to(DEV); Whg=Whf.float().to(DEV)
    e=float((Wg*(Wg@Hg)).sum()); e0=float((Whg*(Whg@Hg)).sum())
    return math.sqrt(max(e,1e-30)/max(e0,1e-30))
def main():
    t00=time.time()
    lf=open(RES/'step0_113.jsonl','w')
    def log(r): lf.write(json.dumps(r)+'\n'); lf.flush(); print(r,flush=True)
    # sources
    rd_src=ShardReader(SRC); rd111=ShardReader(M111); rd95=ShardReader(M95); rdex=ShardReader(MEX)
    Ht={}; Hq={}; Hev={}
    for b in ['WT2','C4','OOD3']: Hev[b]=torch.load(str(EG/f'{b}.pt'),weights_only=False,map_location='cpu')
    for label,key,_,_ in MATS:
        gtfile,gtkey,hqfile=gram_pair(label)
        Ht[label]=torch.load(gtfile,weights_only=False,map_location='cpu')[gtkey].float().contiguous()
        Hq[label]=torch.load(str(hqfile),weights_only=False,map_location='cpu').float().contiguous()
    # top eigenvalues for eval grams
    tops={}; exsq={}
    for label,key,_,egk in MATS:
        for b in ['WT2','C4','OOD3']:
            Hb=Hev[b][egk].float().contiguous()
            tops[(label,b)]=top8_of(Hb)
    def eval_all(W,label,key,egk,ref):
        out={}
        for b in ['WT2','C4','OOD3']:
            sf,sb=sq_full_bulk(ref,W,Hev[b][egk].float(),tops[(label,b)])
            out[f'sqnr_{b}']=round(sf,4); out[f'delta_{b}']=round(sf-exsq[(label,b)],4)
        out['mean3']=round((out['delta_WT2']+out['delta_C4']+out['delta_OOD3'])/3,4)
        return out
    Ws={}; Whfs={}
    for label,key,_,egk in MATS:
        Whf=rd_src.get(key+'.weight').float().contiguous(); Whfs[label]=Whf
        W111=rd111.get(key+'.weight').float().contiguous()
        W95=rd95.get(key+'.weight').float().contiguous()
        Wex=rdex.get(key+'.weight').float().contiguous(); Ws[label]=(W111,W95,Wex)
        for b in ['WT2','C4','OOD3']:
            sf,_=sq_full_bulk(Whf,Wex,Hev[b][egk].float(),tops[(label,b)]); exsq[(label,b)]=sf
        for mname,W in [('v111',W111),('v95',W95),('exl3',Wex)]:
            ev=eval_all(W,label,key,egk,Whf)
            rms=rms_rel(W,Whf)*100
            rec=dict(kind='baseline',matrix=label,key=key,model=mname,ref='teacher_bf16',eval_gram=egk,
                     **ev,rms_pct=round(rms,4),norm_ratio_ht=round(norm_ratio(Whf,W,Ht[label]),6),
                     norm_ratio_hq=round(norm_ratio(Whf,W,Hq[label]),6),
                     rms_pct_v115=round(rms,4))
            log(rec)
    # ablation
    MODES=['default','ridge','blend05','var']
    for label,key,_,egk in MATS:
        Whf=Whfs[label]
        for hsrc,Hraw in [('Hq',Hq[label]),('Ht',Ht[label])]:
            for p in (0.65,0.80):
                for mult in (1.04,1.08):
                    t1=time.time()
                    r=quantize_113_module(key,Hraw,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),
                                          mult=mult,cap=0.328,p_bal=p,su_mode='default',return_su_modes=MODES)
                    st=r['stats']; assert st['bit_error']==0.0,st
                    for mode in MODES:
                        md=r['su_modes'][mode]; W=md['W']; ms=md['stats']
                        ev=eval_all(W,label,key,egk,Whf)
                        rec=dict(kind='ablation',matrix=label,key=key,Hsrc=hsrc,p=p,mult=mult,su_mode=mode,
                                 bit_error=st['bit_error'],rms_pct=round(ms['rms']*100,4),maxd=ms['maxd'],
                                 sqnr_hraw=ms['sqnr_hraw'],**ev,
                                 norm_ratio_ht=round(norm_ratio(Whf,W,Ht[label]),6),
                                 norm_ratio_hq=round(norm_ratio(Whf,W,Hq[label]),6),
                                 Delta_star=st['Delta_star'],damp_star=st['damp_star'],iter0_s=st['iter0_s'],bcd_s=st['bcd_sec'],pack_s=st['pack_s'],solve_s=st['solve_s'],wall_s=round(time.time()-t1,1))
                        log(rec)
                    print('ABL',label,hsrc,'p',p,'mult',mult,'default rms',round(r['su_modes']['default']['stats']['rms']*100,2),'t',round(time.time()-t1,1),'tot',round(time.time()-t00,0),flush=True)
                    del r; gc.collect(); torch.cuda.empty_cache()
    # summaries
    import collections
    abl=[json.loads(l) for l in open(RES/'step0_113.jsonl') if '"ablation"' in l]
    base={}
    for l in open(RES/'step0_113.jsonl'):
        r=json.loads(l)
        if r.get('kind')=='baseline': base[(r['matrix'],r['model'])]=r
    # aggregate over 4 matrices
    ag=collections.defaultdict(list)
    for r in abl: ag[(r['Hsrc'],r['p'],r['mult'],r['su_mode'])].append(r)
    v111_mean3=sum(base[(m,'v111')]['mean3'] for m,_,_,_ in MATS)/4
    v111_dood=sum(base[(m,'v111')]['delta_OOD3'] for m,_,_,_ in MATS)/4
    v111_ht=sum(base[(m,'v111')]['norm_ratio_ht'] for m,_,_,_ in MATS)/4
    v95_mean3=sum(base[(m,'v95')]['mean3'] for m,_,_,_ in MATS)/4
    v95_dood=sum(base[(m,'v95')]['delta_OOD3'] for m,_,_,_ in MATS)/4
    exl_rms=sum(base[(m,'exl3')]['rms_pct'] for m,_,_,_ in MATS)/4
    v111_rms=sum(base[(m,'v111')]['rms_pct'] for m,_,_,_ in MATS)/4
    v95_rms=sum(base[(m,'v95')]['rms_pct'] for m,_,_,_ in MATS)/4
    print('\nSUMMARY v111 mean3 %.3f dOOD3 %.3f rms %.2f normratio %.4f; v95 mean3 %.3f dOOD3 %.3f rms %.2f; exl3 rms %.2f'%(v111_mean3,v111_dood,v111_rms,v111_ht,v95_mean3,v95_dood,v95_rms,exl_rms),flush=True)
    for k,v in sorted(ag.items(),key=lambda kv:(-sum(x['mean3'] for x in kv[1])/4)):
        m3=sum(x['mean3'] for x in v)/4; do=sum(x['delta_OOD3'] for x in v)/4; rms=sum(x['rms_pct'] for x in v)/4; mx=max(x['rms_pct'] for x in v); nr=sum(x['norm_ratio_ht'] for x in v)/4
        rec=dict(kind='summary',Hsrc=k[0],p=k[1],mult=k[2],su_mode=k[3],mean3=round(m3,4),delta_OOD3=round(do,4),rms_pct=round(rms,4),rms_max_pct=round(mx,4),norm_ratio_ht=round(nr,4),
                 improves_v111_mean3=bool(m3>v111_mean3),improves_v111_OOD3=bool(do>v111_dood),rms_ok_all=bool(mx<=33.5))
        lf.write(json.dumps(rec)+'\n'); lf.flush()
    lf.close(); print('STEP0_113 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
