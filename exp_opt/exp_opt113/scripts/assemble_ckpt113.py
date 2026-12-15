"""exp113: assemble work/welq_col256_v113.pt + acct113.jsonl from completed work/layers_v113/layer_0..35.pt."""
import sys,os,json,time,gc,math,torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from codebooks110 import build_luts
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results'); LD=WORK/'layers_v113'
def sign_tensor(n):
    from packed75 import signs
    s=signs(n)
    if isinstance(s,torch.Tensor): return s.to(torch.int8).cpu().contiguous()
    return torch.from_numpy(np.asarray(s).astype(np.int8)).cpu()
def main():
    t00=time.time()
    recipe=json.load(open(str(WORK/'lock_recipe113.json')))
    lam=float(recipe.get('lam',0.0))
    luts=build_luts(); icdf_u16=luts['icdf_mag'].astype(np.float16).view(np.uint16)
    icdf_pack=(icdf_u16[0::2].astype(np.uint32)|(icdf_u16[1::2].astype(np.uint32)<<np.uint32(16))).reshape(64)
    sign_tabs={str(n):sign_tensor(n) for n in (1024,4096,12288)}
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
              save_s=round(save_s,1),wall_total_s=round(sum(r['wall_s'] for r in llast.values())+save_s,1),max_rms=max(r['rms'] for r in last.values()),
              mean_rms=round(float(np.mean([r['rms'] for r in last.values()])),4),max_bit_error=max(r['bit_error'] for r in last.values()),
              n_over_33p5=int(sum(r['rms']>0.335 for r in last.values())),n_over_35=int(sum(r['rms']>0.35 for r in last.values())),
              refit_accept_count=int(sum(bool(r['refit_accept']) for r in last.values())),recipe=recipe,
              zero_lambada_calibration=True)
    acct['overhead_s']=round(acct['solve_sum_s']-acct['iter0_s']-acct['bcd_s']-acct['pack_s']-acct['bal_s']-acct['ctx_s'],1)
    open(RES/'acct113.jsonl','w').write(json.dumps(dict(kind='acct',**acct))+'\n')
    print('ASSEMBLE_CKPT113 DONE',acct,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
