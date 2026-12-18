"""exp124 Step2: encode full 160,003,584-row Engram table with winning WELQ-Engram-v2
(Had128+V2-Trellis-4bpw L=5 TB_circ fast-scale) + build compact full/smoke tables."""
import sys, os, json, time, math, hashlib, gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); sys.path.insert(0,str(ROOT))
import numpy as np, torch
from safetensors import safe_open
from welq.quant.engram_codec_v2 import V2Trellis4Codec
EXP=ROOT/'exp_opt/exp_opt124'; WORK=EXP/'work'; RES=EXP/'results'; DEV='cuda:0'
BD='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'
BASE=next((ROOT/'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
ROWS_TOTAL=160_003_584; ROW_BYTES=66; SHARD_ROWS=1_250_028; N_SHARDS=128
OUTFILE=WORK/'engram_v2_had128_v2trellis4_l5_tb.bin'
def log(rec):
    with open(RES/'step2_engram_full124.jsonl','a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,sort_keys=True),flush=True)
@torch.no_grad()
def enc_chunks(codec, tab_path, out_path, chunk=65536):
    tab=np.load(str(tab_path),mmap_mode='r'); n=tab.shape[0]
    buf=np.lib.format.open_memmap(str(out_path),mode='w+',dtype=np.uint16,shape=(n,128))
    t0=time.time()
    for a in range(0,n,chunk):
        b=min(n,a+chunk)
        x=torch.from_numpy(np.asarray(tab[a:b])).view(torch.bfloat16).to(DEV)
        # fast single-pass encode then decode
        p=codec.encode_rows_fast_scale(x)
        xh=codec.decode_packed(p['codes'],p['scale_f16']).to(torch.bfloat16).cpu()
        buf[a:b]=xh.view(torch.uint16).numpy()
        del x,p,xh
        if (a//chunk)%8==0: print('compact',Path(out_path).parent.name,a,'/',n,'%.1fs'%(time.time()-t0),flush=True)
    buf.flush(); del buf,tab
    shutil_like_link(tab_path,out_path)
def shutil_like_link(orig,new):
    d=Path(new).parent
    lut=d/'lut.npy'
    if lut.exists() or lut.is_symlink(): lut.unlink()
    src=Path(orig).parent/'lut.npy'
    os.symlink(str(src.resolve()),str(lut))
    meta=dict(kind='engram_compact_v2',codec='Had128+V2-Trellis-4bpw-L5-TB-fast',
              n_unique_rows=int(np.load(str(new),mmap_mode='r').shape[0]),rows_total=160003584,
              table_bytes=int(Path(new).stat().st_size),lut_symlink=str(src.resolve()))
    (d/'meta.json').write_text(json.dumps(meta,indent=1,sort_keys=True))
def main():
    t00=time.time(); lp=RES/'step2_engram_full124.jsonl'
    if lp.exists(): lp.unlink()
    codec=V2Trellis4Codec(L=5,n_lut=1024,tb_mode=2,Kc=8,device=DEV,build_dir=BD,scale_mult=1.15,ls_refine=True)
    # compact tables for plug-in eval
    cf=WORK/'compact_full_v2'; cs=WORK/'compact_smoke_v2'; cf.mkdir(parents=True,exist_ok=True); cs.mkdir(parents=True,exist_ok=True)
    enc_chunks(codec, Path('/dev/shm/engram_compact_full_bf16/table.npy'), cf/'table.npy')
    enc_chunks(codec, ROOT/'exp_opt/exp_opt115/work/engram_compact_smoke115/table.npy', cs/'table.npy')
    log(dict(kind='compact124',full_dir=str(cf),smoke_dir=str(cs),wall_s=round(time.time()-t00,1)))
    # full table streaming encode
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    prefix='model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    big=np.memmap(str(OUTFILE),dtype=np.uint8,mode='w+',shape=(ROWS_TOTAL,ROW_BYTES))
    rng=np.random.default_rng(123)
    sample_rows=np.sort(rng.choice(ROWS_TOTAL,4096,replace=False)).astype(np.int64)
    sample_buf=np.empty((len(sample_rows),ROW_BYTES),dtype=np.uint8); sp=0
    enc_s=0.0
    for sh in range(N_SHARDS):
        sh_key=f'{prefix}.shard_{sh}.weight'
        with safe_open(str(BASE/wm[sh_key]), framework='pt', device='cpu') as fh:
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
        if sh%8==0 or sh==N_SHARDS-1:
            print('shard',sh,'/',N_SHARDS,'elapsed %.1fs'%(time.time()-t00),'enc_s %.1f'%enc_s,flush=True)
    big.flush(); del big
    assert sp==len(sample_rows)
    file_bytes=OUTFILE.stat().st_size
    assert file_bytes==ROWS_TOTAL*ROW_BYTES==10560236544
    # read sample back exact bytes
    mm=np.memmap(str(OUTFILE),dtype=np.uint8,mode='r',shape=(ROWS_TOTAL,ROW_BYTES))
    back=np.asarray(mm[sample_rows])
    bitexact=int(np.abs(back.astype(np.int16)-sample_buf.astype(np.int16)).max())
    del mm
    assert bitexact==0
    rec=dict(kind='engram_full124',codec='Had128+V2-Trellis-4bpw-L5-TB-fast',L=5,n_lut=1024,scale_mult=1.15,
             rows_total=ROWS_TOTAL,bytes_per_row=66,file_bytes=int(file_bytes),ceiling=10560240920,
             le_ceiling=bool(file_bytes<=10560240920),encode_wall_s=round(time.time()-t00,1),
             encode_gpu_s=round(enc_s,1),sample_rows=int(len(sample_rows)),reload_byte_error=float(bitexact),
             full_compact=str(cf.relative_to(ROOT)) if str(cf).startswith(str(ROOT)) else str(cf),
             smoke_compact=str(cs.relative_to(ROOT)) if str(cs).startswith(str(ROOT)) else str(cs),
             sha256=hashlib.sha256(OUTFILE.read_bytes()).hexdigest() if False else '')
    log(rec)
if __name__=='__main__': main()
