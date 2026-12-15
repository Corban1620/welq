"""exp111: assemble work/welq_col256_v111.pt from per-layer layer_*.pt files + accounting acct111.json."""
import sys,os,json,time,torch,statistics
sys.path[:0]=['../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from packed75 import signs
WORK=Path('../exp_opt111/work'); RES=Path('../exp_opt111/results'); LD=WORK/'layers_v111'
def main():
    t0=time.time(); LD.mkdir(parents=True,exist_ok=True)
    lfs=sorted(LD.glob('layer_*.pt'))
    print('layer files',len(lfs),flush=True)
    mats={}
    for f in lfs:
        d=torch.load(str(f),weights_only=False,map_location='cpu')
        for k,e in d.get('matrices',{}).items():
            mats[k]=e
    assert len(mats)==252, len(mats)
    icdf_pack=None
    try:
        luts=torch.load('../exp_opt109/work/luts110.pt',weights_only=False,map_location='cpu')
        u16=luts['icdf_mag'].astype(np.float16).view(np.uint16)
        icdf_pack=torch.from_numpy((u16[0::2].astype(np.uint32)|(u16[1::2].astype(np.uint32)<<np.uint32(16))).reshape(64).copy())
    except Exception as ex:
        print('lut fallback',ex)
    sign_tabs={str(n):signs(n).to(torch.int8).cpu() for n in (1024,4096,12288)}
    entries={}
    for k,e in mats.items():
        entries[k]=dict(packed_u4=e['packed_u4'].contiguous(),su=e['su'].half().contiguous(),sv=e['sv'].half().contiguous(),
                        rows=int(e['rows']),cols=int(e['cols']),p_bal=float(e['p_bal']),rms=float(e['stats']['rms']),
                        bit_error=float(e['stats']['bit_error']),damp_star=e['stats']['damp_star'],Delta_star=float(e['stats']['Delta_star']),
                        iter0_rms=float(e['stats']['iter0_rms']),refit_accept=bool(e['stats']['refit_accept']))
    out=dict(format='WELQ-Trellis-Col256-V2-L14-ICDF-Par-v5',variant='V2-L14-ICDF',L=10,k=4,V=2,Wbits=14,
             blk_in=4096,blk_out=128,mult=1.08,bpar=16,passes='P4a',
             p_schedule='p=1.0 L0-5 q/k/v/o; p=0.85 L6-11 q/k/v/o; p=0.65 L12-35 attn + all gate/up/down',
             icdf_lut_u32=icdf_pack.contiguous(),sign_tables=sign_tabs,
             matrices=entries,seed=42,
             source_grams='cached exp92 TriMix cal256 p0.65 (128 C4-train + 64 FineWeb-Edu + 64 WT2-train; zero LAMBADA)')
    ck=WORK/'welq_col256_v111.pt'; t_save=time.time(); torch.save(out,str(ck)); save_s=time.time()-t_save
    payload=sum(int(e['packed_u4'].numel()*4) for e in entries.values())
    scales=sum(int(e['su'].numel()*2+e['sv'].numel()*2) for e in entries.values())
    lut_bytes=int(out['icdf_lut_u32'].numel()*4) if out['icdf_lut_u32'] is not None else 0
    sign_bytes=sum(int(v.numel()) for v in sign_tabs.values())
    fsize=os.path.getsize(str(ck)); tot=sum(e['rows']*e['cols'] for e in entries.values())
    resh=[json.loads(l) for l in open(RES/'full252_111.jsonl') if l.strip()]
    last={r['key']:r for r in resh if 'key' in r}
    assert len(last)==252, len(last)
    acct=dict(n_matrices=len(mats),total_params=tot,payload_bytes=payload,scale_bytes=scales,lut_bytes=lut_bytes,sign_bytes=sign_bytes,
              linear_payload_bytes=payload+scales+lut_bytes,file_bytes=int(fsize),
              bpw_payload=payload*8/tot,bpw_linear=(payload+scales+lut_bytes)*8/tot,bpw_file=fsize*8/tot,
              nominal_2p00630_bytes=int(round(tot*2.00630/8)),save_s=round(save_s,1),
              capture_s=0.0,capture_source='cached exp92 TriMix cal256 grams (no capture needed)',
              iter0_s=round(sum(r['iter0_s'] for r in last.values()),1),bcd_s=round(sum(r['bcd_sec'] for r in last.values()),1),
              pack_s=round(sum(r['pack_s'] for r in last.values()),1),bal_s=round(sum(r['bal_s'] for r in last.values()),1),
              ctx_s=round(sum(r['ctx_s'] for r in last.values()),1),solve_sum_s=round(sum(r['solve_s'] for r in last.values()),1))
    acct['overhead_s']=round(acct['solve_sum_s']-acct['iter0_s']-acct['bcd_s']-acct['pack_s']-acct['bal_s']-acct['ctx_s'],1)
    acct['max_rms']=max(e['rms'] for e in entries.values()); acct['mean_rms']=round(statistics.mean(e['rms'] for e in entries.values()),4)
    acct['max_bit_error']=max(e['bit_error'] for e in entries.values())
    acct['n_over_33p5']=sum(1 for e in entries.values() if e['rms']>0.335); acct['n_over_35']=sum(1 for e in entries.values() if e['rms']>0.35)
    acct['refit_accept_count']=sum(1 for e in entries.values() if e['refit_accept'])
    acct['damp_star_hist']={str(d):sum(1 for e in entries.values() if abs(float(e['damp_star'])-d)<1e-9) for d in sorted({float(e['damp_star']) for e in entries.values()})}
    json.dump(acct,open(RES/'acct111.json','w'),indent=2)
    print('PACK_V111 DONE',acct,'%.0fs'%(time.time()-t0),flush=True)
if __name__=='__main__': main()
