"""exp125 Step0: recreate the deleted exp124 WELQ-Engram-v2 full 66B/row file
deterministically (T=64 TB_circ full wrap preserved = bit-identical codec), and build
the cal_long compact decoded WELQ-Engram-v2 table for live prefix replay."""
import sys, os, json, time, math, hashlib, gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps']:
    if str(p) not in sys.path: sys.path.insert(0,p)
import numpy as np, torch
from safetensors import safe_open
from welq.quant.engram_codec_v2 import V2Trellis4Codec
from welq.quant.codec import Col256Codec
EXP=ROOT/'exp_opt/exp_opt125'; WORK=EXP/'work'; RES=EXP/'results'; DEV='cuda:0'
BD='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/extbuild_viterbi125'
BASE=next((ROOT/'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
ROWS_TOTAL=160_003_584; ROW_BYTES=66; SHARD_ROWS=1_250_028; N_SHARDS=128
OUTFILE=ROOT/'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin'
NGRAM_SRC=ROOT/'exp_opt/exp_opt120/work/ngram_cal_long'
NGRAM_OUT=WORK/'ngram_cal_long_v2'

def sha256_file(p, chunk=32*1024*1024):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

@torch.no_grad()
def main():
    t00=time.time(); logf=open(RES/'step0_engram_rebuild125.jsonl','w')
    def log(rec):
        logf.write(json.dumps(rec,sort_keys=True)+'\n'); logf.flush(); print(json.dumps(rec,sort_keys=True),flush=True)
    # sanity: T64 TB_circ must preserve full 64-step pass1 (not 32)
    ksrc=Path(ROOT/'welq/kernels/viterbi_col256.hip').read_text()
    assert 'constexpr int K_WRAP=(T==128)?32:T;' in ksrc
    codec=V2Trellis4Codec(L=5,n_lut=1024,tb_mode=2,Kc=8,device=DEV,build_dir=BD,scale_mult=1.15,ls_refine=True)
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    prefix='model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    OUT=Path(OUTFILE)
    big=np.memmap(str(OUT),dtype=np.uint8,mode='w+',shape=(ROWS_TOTAL,ROW_BYTES))
    rng=np.random.default_rng(125)
    sample_rows=np.sort(rng.choice(ROWS_TOTAL,4096,replace=False)).astype(np.int64)
    sample_buf=np.empty((len(sample_rows),ROW_BYTES),dtype=np.uint8); sp=0
    enc_s=0.0
    for sh in range(N_SHARDS):
        sh_key=f'{prefix}.shard_{sh}.weight'
        with safe_open(str(BASE/wm[sh_key]),framework='pt',device='cpu') as fh:
            W=fh.get_tensor(sh_key)
        assert tuple(W.shape)==(SHARD_ROWS,128)
        Wu=W.view(torch.uint16).numpy()
        lo=sh*SHARD_ROWS; hi=(sh+1)*SHARD_ROWS
        for a in range(0,SHARD_ROWS,65536):
            b=min(SHARD_ROWS,a+65536); c=b-a
            x=torch.from_numpy(np.ascontiguousarray(Wu[a:b])).view(torch.bfloat16).to(DEV)
            te=time.time(); p=codec.encode_rows_fast_scale(x); torch.cuda.synchronize(); enc_s+=time.time()-te
            codes=p['codes'].cpu().numpy().astype(np.uint8)
            sb=p['scale_f16'].cpu().to(torch.float16).view(torch.uint16).numpy().astype('<u2')
            buf=np.empty((c,ROW_BYTES),dtype=np.uint8)
            buf[:,:64]=codes.reshape(c,64); buf[:,64:66]=sb.view(np.uint8).reshape(c,2)
            big[lo+a:lo+b,:]=buf
            while sp<len(sample_rows) and sample_rows[sp]<lo+b:
                if sample_rows[sp]>=lo+a: sample_buf[sp]=buf[int(sample_rows[sp]-(lo+a))]
                sp+=1
            del x,p,codes,sb,buf
        del W,Wu
        if sh%16==0 or sh==N_SHARDS-1:
            print('engram full shard',sh,'/',N_SHARDS,'elapsed %.1fs'%(time.time()-t00),'enc_s %.1f'%enc_s,flush=True)
    big.flush(); del big
    assert sp==len(sample_rows)
    file_bytes=OUT.stat().st_size
    assert file_bytes==10560236544,file_bytes
    mm=np.memmap(str(OUT),dtype=np.uint8,mode='r',shape=(ROWS_TOTAL,ROW_BYTES))
    back=np.asarray(mm[sample_rows])
    reload_biterr=int(np.abs(back.astype(np.int16)-sample_buf.astype(np.int16)).max())
    # decode sample rows and check decode of bytes works (finite, nonzero)
    sa=codec.decode_packed(torch.from_numpy(sample_buf[:,:64].copy()),torch.from_numpy(sample_buf[:,64:66].copy()).view(torch.float16).reshape(-1)).float()
    assert torch.isfinite(sa).all()
    del mm,sa; gc.collect()
    assert reload_biterr==0
    sha=sha256_file(OUT)
    log(dict(kind='engram_rebuild125',file=str(OUT.relative_to(ROOT)),file_bytes=int(file_bytes),ceiling=10560240920,
             le_ceiling=bool(file_bytes<=10560240920),rows_total=ROWS_TOTAL,bytes_per_row=ROW_BYTES,
             codec='Had128+V2-Trellis-4bpw-L5-TB-fast',L=5,n_lut=1024,scale_mult=1.15,tb_mode=2,T=64,
             encode_gpu_s=round(enc_s,2),wall_s=round(time.time()-t00,2),sample_rows=len(sample_rows),
             reload_byte_error=float(reload_biterr),sha256=sha))
    # Build cal_long compact decoded BF16 table for WELQ-Engram-v2 (5,532,590 unique rows)
    t1=time.time(); NGRAM_OUT.mkdir(parents=True,exist_ok=True)
    src=np.load(str(NGRAM_SRC/'table_bf16.npy'),mmap_mode='r')
    n=int(src.shape[0]); assert tuple(src.shape)==(5532590,128),src.shape
    outp=NGRAM_OUT/'table.npy'
    out=np.lib.format.open_memmap(str(outp),mode='w+',dtype=np.uint16,shape=(n,128))
    enc2=0.0; dec2=0.0
    for a in range(0,n,65536):
        b=min(n,a+65536); c=b-a
        x=torch.from_numpy(np.asarray(src[a:b])).view(torch.bfloat16).to(DEV)
        te=time.time(); p=codec.encode_rows_fast_scale(x); torch.cuda.synchronize(); enc2+=time.time()-te
        td=time.time(); xh=codec.decode_packed(p['codes'],p['scale_f16']).to(torch.bfloat16); torch.cuda.synchronize(); dec2+=time.time()-td
        assert tuple(xh.shape)==(c,128)
        out[a:b]=xh.cpu().view(torch.uint16).numpy()
        del x,p,xh
        if (a//65536)%16==0:
            print('cal_long v2 compact',a,'/',n,'%.1fs'%(time.time()-t1),flush=True)
    out.flush(); del out,src
    meta=dict(kind='ngram_cal_long_v2',codec='Had128+V2-Trellis-4bpw-L5-TB-fast',L=5,n_lut=1024,
              scale_mult=1.15,n_unique_rows=n,table_bytes=int(outp.stat().st_size),
              source_table=str((NGRAM_SRC/'table_bf16.npy').relative_to(ROOT)),
              uniq=str((NGRAM_SRC/'uniq.npy').relative_to(ROOT)),
              encode_gpu_s=round(enc2,2),decode_gpu_s=round(dec2,2),wall_s=round(time.time()-t1,2),
              sha256=sha256_file(outp))
    (NGRAM_OUT/'meta.json').write_text(json.dumps(meta,indent=1,sort_keys=True))
    log(meta)
    logf.close()
if __name__=='__main__': main()
