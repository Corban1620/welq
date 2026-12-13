"""fastcore bench: GPU decode bit-identity + quantize L1-down timing (fresh vs memoized) vs exp92 pace."""
import sys,os,json,time,gc,torch
sys.path[:0]=['.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
EXP=Path(__file__).resolve().parents[2]
from fastcore.pack import CodecGPU, pack8_fast, unpack8_fast
from sphere79 import LeaderCoder
def main():
    t00=time.time()
    coder=LeaderCoder(32); codec=CodecGPU(coder)
    ckpt=torch.load(str(EXP/'exp_opt89/work/welq_sphere_v89.pt'),weights_only=False,map_location='cpu')
    out={}
    for key in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
        pu=ckpt['matrices'][key]['packed_u64']
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw,k=unpack8_fast(hi,lo)
        t=time.time(); V_ref=coder.decode(k.reshape(-1),rw.reshape(-1)); t_ref=time.time()-t
        kt=torch.from_numpy(k.reshape(-1)).to('cuda:0'); rt=torch.from_numpy(rw.reshape(-1)).to('cuda:0')
        torch.cuda.synchronize(); t=time.time(); Vg=codec.decode(kt,rt); torch.cuda.synchronize(); t_gpu=time.time()-t
        eq=bool(torch.equal(Vg.cpu(),torch.from_numpy(V_ref)))
        # encode timing on GPU-decoded V (as codes -> V roundtrip source)
        torch.cuda.synchronize(); t=time.time(); ks2,rw2=codec.encode(Vg.contiguous()); torch.cuda.synchronize(); t_enc=time.time()-t
        hi2,lo2=pack8_fast(rw2.cpu().numpy().reshape(-1,8),ks2.cpu().numpy().reshape(-1,8))
        eq_pack=bool((hi2==hi).all() and (lo2==lo).all())
        rec=dict(key=key,cpu_decode_s=round(t_ref,2),gpu_decode_s=round(t_gpu,2),gpu_encode_s=round(t_enc,2),decode_equal=eq,pack_equal=eq_pack)
        out[key]=rec; print(rec,flush=True)
        assert eq and eq_pack
        del V_ref,Vg,kt,rt,pu; gc.collect(); torch.cuda.empty_cache()
    # quantize L1 down fresh vs memoized (TriMix gram from exp92 fullcal if present else exp90 calC4_256 pattern: use exp92 full L1 down gram)
    from fastcore.quantize import quantize_fc, bal_H_cached
    from diag73 import SRC
    FD=EXP/'exp_opt92/work/grams92/full/L1.pt'
    if FD.exists():
        G=torch.load(str(FD),weights_only=False)
        Hraw=G['down']
        key='model.layers.1.mlp.down_proj'
        t=time.time(); Hb=bal_H_cached(Hraw,0.65,f'{FD}:down'); print('bal_H %.1fs'%(time.time()-t),flush=True)
        CACHE=EXP/'exp_opt2/work/fastcore_cache'
        t=time.time(); r1=quantize_fc(key,Hb,Hcal_raw=Hraw,gram_id=f'{FD}:down',p_bal=0.65,cache_dir=str(CACHE),rlim_mode='step2'); t1=time.time()-t
        t=time.time(); r2=quantize_fc(key,Hb,Hcal_raw=Hraw,gram_id=f'{FD}:down',p_bal=0.65,cache_dir=str(CACHE),rlim_mode='step2'); t2=time.time()-t
        rec=dict(quantize_L1down_fresh_s=round(t1,1),quantize_L1down_memo_s=round(t2,2),stats=r1['stats'],cache_hit_stats=r2['stats'])
        json.dump(rec,open('results_fastcore_bench.json','w'),indent=2,default=str)
        print('quantize fresh %.1fs memo %.2fs stats'%(t1,t2),r1['stats'],flush=True)
        print('memo stats',r2['stats'],flush=True)
    json.dump(out,open('results_fastcore_codec.json','w'),indent=2)
    print('BENCH FASTCORE DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
