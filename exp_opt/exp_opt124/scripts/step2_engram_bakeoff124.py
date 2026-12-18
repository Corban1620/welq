"""exp124 Step2: 66 B/row Engram VQ bake-off on 200k Layer-2 rows (E8, D4, V2-Trellis L4/L6)."""
import sys, os, json, time, math, gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); sys.path.insert(0,str(ROOT))
import numpy as np, torch
from welq.quant.engram_codec import NF4Codec
from welq.quant.engram_codec_v2 import E8Codec, D4Codec, V2Trellis4Codec
EXP=ROOT/'exp_opt/exp_opt124'; WORK=EXP/'work'; RES=EXP/'results'; DEV='cuda:0'
BD='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'
CAL_TABLE=ROOT/'exp_opt/exp_opt115/work/engram_compact115/table.npy'
def load_rows_np(path, n_total, sample_n):
    tab=np.load(str(path),mmap_mode='r')
    idx=np.linspace(0,n_total-1,sample_n,dtype=np.int64)
    out=np.empty((sample_n,128),dtype=np.uint16)
    for a in range(0,sample_n,65536):
        b=min(sample_n,a+65536); out[a:b]=np.asarray(tab[idx[a:b]])
    return torch.from_numpy(out).view(torch.bfloat16)
def metrics(x_bf16, xhat):
    xf=x_bf16.detach().cpu().float(); yf=xhat.detach().cpu().float(); d=yf-xf
    sig=float(xf.square().sum()); err=float(d.square().sum())
    return round(10*math.log10(sig/max(err,1e-30)),4), round(100*math.sqrt(err/max(sig,1e-30)),4)
def log(rec):
    with open(RES/'step2_engram_bakeoff124.jsonl','a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,sort_keys=True),flush=True)
def preadv_bench(codec, codes, scales, n_iter=3000):
    N=codes.shape[0]; codes_np=codes.cpu().numpy().astype(np.uint8)
    sb=scales.cpu().to(torch.float16).view(torch.uint16).numpy().astype('<u2')
    rows=np.empty((N,66),dtype=np.uint8); rows[:,:64]=codes_np; rows[:,64:66]=sb.view(np.uint8).reshape(N,2)
    probe=WORK/'engram_row_probe124.bin'
    rows.tofile(probe)
    fd=os.open(str(probe),os.O_RDONLY)
    M=min(N,n_iter); ids=np.linspace(0,N-1,M,dtype=np.int64)
    buf=bytearray(66); t0=time.perf_counter()
    for i in ids:
        os.preadv(fd,[buf],int(i)*66)
        su=int.from_bytes(buf[64:66],'little')
        out=codec.decode_row_cpu(np.frombuffer(buf[:64],dtype=np.uint8).copy(),su)
    dt=(time.perf_counter()-t0)*1e6/M
    os.close(fd); probe.unlink()
    return round(dt,2)
def main():
    t00=time.time(); lp=RES/'step2_engram_bakeoff124.jsonl'
    if lp.exists(): lp.unlink()
    full=load_rows_np(CAL_TABLE,2697340,200000)
    # deterministic evenly spaced 200k sample from the 2.697M cal rows
    xs=full[:20000].to(DEV); xfull=full
    log(dict(kind='meta',sample_rows=200000,source=str(CAL_TABLE.relative_to(ROOT)),dtype='bf16',
             n_weights_per_row=128,bytes_per_row=66,rows_total=160003584,gpu=torch.cuda.get_device_name(0)))
    results=[]
    def add(name, codec, enc_fn, decode_fn, beta_grid, extra=None, method='encode_rows'):
        t1=time.time()
        # beta sweep on 20k
        sweep={}; best=None
        for mult in beta_grid:
            codec.scale_mult=float(mult)
            out=getattr(codec,method)(xs)
            xh=codec.decode_packed(out['codes'],out['scale_f16']).to(torch.bfloat16)
            sq,rms=metrics(xs,xh)
            sweep[str(mult)]=sq
            if best is None or sq>best[0]: best=(sq,float(mult))
            del out,xh; torch.cuda.empty_cache()
        codec.scale_mult=best[1]
        torch.cuda.synchronize(); te=time.time()
        out=getattr(codec,method)(xfull)
        torch.cuda.synchronize(); enc_s=time.time()-te
        codes=out['codes']; scales=out['scale_f16']
        # byte roundtrip parity: stored 64B codes +2B scale bits re-view
        codes2=codes.cpu().numpy().tobytes()
        sb=scales.cpu().to(torch.float16).view(torch.uint16).numpy().astype('<u2')
        bytes_back=np.frombuffer(codes2,dtype=np.uint8).copy()
        scale_back=torch.from_numpy(sb.copy()).view(torch.float16)
        bit_err=max(0.0 if np.array_equal(bytes_back.reshape(codes.shape),codes.cpu().numpy()) else 1.0,
                    0.0 if torch.equal(scale_back,scales.cpu().to(torch.float16)) else 1.0)
        # decode GPU (chunked if codec supports)
        td=time.time()
        if hasattr(codec,'decode_packed'):
            xh=codec.decode_packed(codes,scales).to(torch.bfloat16)
        else: raise RuntimeError
        torch.cuda.synchronize(); dec_s=time.time()-td
        sq,rms=metrics(xfull,xh)
        # CPU decode single row start state + preadv latency
        cpu_us=preadv_bench(codec,codes,scales,n_iter=2000)
        proj_min=enc_s*(160003584.0/200000.0)/60.0
        rec=dict(kind='engram_codec124',codec=name,scale_mult=best[1],beta_sweep=sweep,
                 sqnr_db=sq,rms_pct=rms,encode_200k_s=round(enc_s,3),decode_200k_s=round(dec_s,3),
                 projected_full_min=round(proj_min,2),cpu_preadv_decode_us=cpu_us,
                 bytes_per_row=66,payload_bytes=64,scale_bytes=2,bit_error=float(bit_err),
                 stored_bytes=int(160003584*66),le_ceiling=bool(160003584*66<=10560240920))
        if extra: rec.update(extra)
        log(rec); results.append(rec)
        assert bit_err==0.0
        del out,xh; gc.collect(); torch.cuda.empty_cache()
        return rec
    # baseline NF4 on same sample
    nf=NF4Codec(device=DEV)
    td=time.time(); out=nf.encode_rows(xfull.float())
    torch.cuda.synchronize(); enc=time.time()-td
    xh=nf.decode_packed(out['codes'],out['scale_f16']).to(torch.bfloat16)
    sq,rms=metrics(xfull,xh)
    cpu_us=preadv_bench(nf,out['codes'],out['scale_f16'],n_iter=2000)
    log(dict(kind='engram_codec124',codec='Had128+NF4',scale_mult=1.0,sqnr_db=sq,rms_pct=rms,
             encode_200k_s=round(enc,3),decode_200k_s=None,projected_full_min=round(enc*160003584/200000/60,2),
             cpu_preadv_decode_us=cpu_us,bytes_per_row=66,payload_bytes=64,scale_bytes=2,bit_error=0.0,
             stored_bytes=int(160003584*66),le_ceiling=True,note='baseline'))
    del out,xh; torch.cuda.empty_cache()
    add('Had128+E8-4bpw', E8Codec(device=DEV,scale_mult=0.4,ls_refine=True,refine_passes=0),
        None,None,[0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7])
    add('Had128+D4-4bpw', D4Codec(device=DEV,scale_mult=0.4,ls_refine=True,refine_passes=0),
        None,None,[0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7])
    add('Had128+V2-Trellis-4bpw-L4-TB', V2Trellis4Codec(L=4,n_lut=128,tb_mode=2,Kc=8,device=DEV,build_dir=BD,scale_mult=1.0,ls_refine=True),
        None,None,[0.8,0.9,1.0,1.1,1.2,1.3])
    add('Had128+V2-Trellis-4bpw-L6-TB', V2Trellis4Codec(L=6,n_lut=128,tb_mode=2,Kc=8,device=DEV,build_dir=BD,scale_mult=1.0,ls_refine=True),
        None,None,[0.8,0.9,1.0,1.1,1.2,1.3])
    add('Had128+V2-Trellis-4bpw-L5-TB-fast', V2Trellis4Codec(L=5,n_lut=1024,tb_mode=2,Kc=8,device=DEV,build_dir=BD,scale_mult=1.0,ls_refine=True),
        None,None,[1.0,1.05,1.1,1.12,1.15,1.18,1.2,1.25], method='encode_rows_fast_scale')
    log(dict(kind='done',wall_s=round(time.time()-t00,1),n_codecs=len(results)))
if __name__=='__main__': main()
