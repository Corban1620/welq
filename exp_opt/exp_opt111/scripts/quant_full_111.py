"""exp111 Step1: resumable full 252-matrix quantization (V2-L14-ICDF Col256, P4a B16 mult1.08 Bld1, p-schedule) + pack work/welq_col256_v111.pt."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from quant111 import quantize_111_module
from codebooks110 import build_luts
WORK=Path('../exp_opt111/work'); RES=Path('../exp_opt111/results'); LD=WORK/'layers_v111'
FD=Path('../exp_opt92/work/grams92/full')
PROJ=[('self_attn.q_proj','attn','q'),('self_attn.k_proj','attn','k'),('self_attn.v_proj','attn','v'),
      ('self_attn.o_proj','o','o'),('mlp.gate_proj','mlp','gate'),('mlp.up_proj','mlp','up'),('mlp.down_proj','down','down')]
def p_for(L,type_):
    if type_ in ('q','k','v','o'):
        if L<=5: return 1.0
        if L<=11: return 0.85
    return 0.65
def main():
    LD.mkdir(parents=True,exist_ok=True)
    t00=time.time()
    lf=open(RES/'full252_111.jsonl','a')
    # done keys across layer files
    done=set()
    for f in LD.glob('layer_*.pt'):
        try:
            d=torch.load(str(f),weights_only=False,map_location='cpu')
            done.update(d.get('matrices',{}).keys())
        except Exception: pass
    print('resume done',len(done),flush=True)
    failed=[]
    for L in range(36):
        lfpath=LD/f'layer_{L}.pt'
        ld=torch.load(str(lfpath),weights_only=False,map_location='cpu') if lfpath.exists() else dict(layer=L,matrices={})
        G=None
        for suffix,gk,type_ in PROJ:
            key=f'model.layers.{L}.{suffix}'
            if key in ld['matrices']: continue
            if G is None: G=torch.load(str(FD/f'L{L}.pt'),weights_only=False)
            Hraw=G[gk]
            p=p_for(L,type_)
            t1=time.time()
            try:
                r=quantize_111_module(key,Hraw,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=(0.45,0.20,0.08,0.03),mult=1.08,cap=0.328,p_bal=p)
            except Exception as e:
                print('FAIL',key,e,flush=True); failed.append((key,str(e))); continue
            ld['matrices'][key]=dict(packed_u4=r['packed_u4'],su=r['su'],sv=r['sv'],stats=r['stats'],p_bal=p,
                                     rows=r['stats']['rows'],cols=r['stats']['cols'])
            torch.save(ld,str(lfpath))
            rec=dict(key=key,layer=L,type=type_,gram=gk,p_bal=p,**r['stats'],wall_s=round(time.time()-t1,1))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print('Q',key,'p',p,'rms',r['stats']['rms'],'iter0',r['stats']['iter0_s'],'bcd',r['stats']['bcd_sec'],'pack',r['stats']['pack_s'],'tot',r['stats']['solve_s'],'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        if G is not None: del G; gc.collect(); torch.cuda.empty_cache()
    if failed:
        print('FAILED',failed,flush=True); return
    # assemble checkpoint from layer files
    print('assembling checkpoint...',flush=True)
    luts=build_luts()
    icdf_u16=luts['icdf_mag'].astype(np.float16).view(np.uint16)
    icdf_pack=(icdf_u16[0::2].astype(np.uint32)|(icdf_u16[1::2].astype(np.uint32)<<np.uint32(16))).reshape(64)
    from packed75 import signs
    sign_tabs={str(n):torch.from_numpy(signs(n).astype(np.int8)).cpu() for n in (1024,4096,12288)}
    mats={}
    for L in range(36):
        d=torch.load(str(LD/f'layer_{L}.pt'),weights_only=False,map_location='cpu')
        for k,e in d['matrices'].items():
            mats[k]=dict(packed_u4=e['packed_u4'].contiguous(),su=e['su'].half().contiguous(),sv=e['sv'].half().contiguous(),
                         rows=int(e['rows']),cols=int(e['cols']),p_bal=float(e['p_bal']),rms=float(e['stats']['rms']),
                         bit_error=float(e['stats']['bit_error']),damp_star=e['stats']['damp_star'],Delta_star=e['stats']['Delta_star'])
    assert len(mats)==252, len(mats)
    out=dict(format='WELQ-Trellis-Col256-V2-L14-ICDF-Par-v5',variant='V2-L14-ICDF',L=10,k=4,V=2,Wbits=14,
             blk_in=4096,blk_out=128,mult=1.08,bpar=16,passes='P4a',p_schedule='p=1.0 L0-5 q/k/v/o; p=0.85 L6-11 q/k/v/o; p=0.65 L12-35 attn + all gate/up/down',
             icdf_lut_u32=torch.from_numpy(icdf_pack.copy()).contiguous(),sign_tables=sign_tabs,matrices=mats,seed=42,
             source_grams='cached exp92 TriMix cal256 p0.65 (128 C4-train + 64 FineWeb-Edu + 64 WT2-train; zero LAMBADA)')
    ck=WORK/'welq_col256_v111.pt'
    t_save=time.time(); torch.save(out,str(ck)); save_s=time.time()-t_save
    payload=sum(int(e['packed_u4'].numel()*4) for e in mats.values())
    scales=sum(int(e['su'].numel()*2+e['sv'].numel()*2) for e in mats.values())
    lut_bytes=int(out['icdf_lut_u32'].numel()*4)
    signs_bytes=sum(int(v.numel()) for v in sign_tabs.values())
    fsize=os.path.getsize(str(ck))
    tot_params=sum(e['rows']*e['cols'] for e in mats.values())
    acct=dict(n_matrices=len(mats),total_params=tot_params,payload_bytes=payload,scale_bytes=scales,lut_bytes=lut_bytes,sign_bytes=signs_bytes,
              linear_payload_bytes=payload+scales+lut_bytes,file_bytes=int(fsize),
              bpw_linear=(payload+scales+lut_bytes)*8/tot_params,bpw_file=fsize*8/tot_params,
              nominal_2p00630_bytes=int(round(tot_params*2.00630/8)),capture_s=0.0,capture_source='cached exp92 TriMix cal256 grams (no capture needed)',
              save_s=round(save_s,1),pack_s=0.0,wall_total_s=round(time.time()-t00,1),
              iter0_s=0.0,bcd_s=0.0)
    # aggregate timings from jsonl
    rows=[json.loads(l) for l in open(RES/'full252_111.jsonl')]
    rows=[r for r in rows if 'key' in r]
    last={}
    for r in rows: last[r['key']]=r
    assert len(last)==252, len(last)
    acct['iter0_s']=round(sum(r['iter0_s'] for r in last.values()),1)
    acct['bcd_s']=round(sum(r['bcd_s'] for r in last.values()),1)
    acct['pack_s']=round(sum(r['pack_s'] for r in last.values()),1)
    acct['bal_s']=round(sum(r['bal_s'] for r in last.values()),1)
    acct['ctx_s']=round(sum(r['ctx_s'] for r in last.values()),1)
    acct['solve_sum_s']=round(sum(r['solve_s'] for r in last.values()),1)
    acct['overhead_s']=round(acct['solve_sum_s']-acct['iter0_s']-acct['bcd_s']-acct['pack_s']-acct['bal_s']-acct['ctx_s'],1)
    acct['max_rms']=max(r['rms'] for r in last.values()); acct['mean_rms']=round(sum(r['rms'] for r in last.values())/252,4)
    acct['max_bit_error']=max(r['bit_error'] for r in last.values())
    acct['n_over_33p5']=sum(1 for r in last.values() if r['rms']>0.335)
    acct['n_over_35']=sum(1 for r in last.values() if r['rms']>0.35)
    json.dump(acct,open(RES/'acct111.json','w'),indent=2)
    print('QUANT_FULL_111 DONE',acct,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
