"""Download Mia EXL3-v3-16GB weights to a local model dir using /run/media for shards
and /dev/shm for the 10.56 GB ngram file (temporary; deleted after scoring)."""
import json, os, sys, time, hashlib, urllib.request, shutil
from pathlib import Path
V2 = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-16GB')
V3 = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v3-16GB')
META = Path('/home/corba/exp123_work/meta/v3-16GB')
SHM = Path('/dev/shm/mia_v3_ngram.safetensors')
REPO = 'Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB'
FILES = {
 'model-00001-of-00002.safetensors': ('e7f064561d3907d73089e29b959680398f217eeeda44d9c44562c749fc76eb9c', V3/'model-00001-of-00002.safetensors'),
 'model-00002-of-00002.safetensors': ('359828ba6644a00e31564614a7fb3dc6bc106863231d6cdf4769c5c2234849a8', V3/'model-00002-of-00002.safetensors'),
 'ngram_embedding.safetensors': ('5d22d2e0b3000ca2e34f549eae0272a694dceb6b70fe0e222cb0d6c5e668d1e3', SHM),
}
def dl(fn, sha, dst):
    if dst.exists() and dst.stat().st_size > 0:
        print('exists',fn,dst.stat().st_size,flush=True); return
    url=f'https://huggingface.co/{REPO}/resolve/main/{fn}'
    tmp=dst.with_suffix(dst.suffix+'.part')
    h=hashlib.sha256(); n=0; t0=time.time(); last=t0
    with urllib.request.urlopen(url,timeout=120) as r, open(tmp,'wb') as f:
        total=int(r.headers.get('Content-Length',0)); print('start',fn,total,flush=True)
        while True:
            b=r.read(8*1024*1024)
            if not b: break
            f.write(b); h.update(b); n+=len(b)
            if time.time()-last>10:
                print(f'{fn} {n/1e9:.2f}/{total/1e9:.2f} GB {n/(time.time()-t0)/1e6:.1f} MB/s',flush=True); last=time.time()
    dig=h.hexdigest()
    assert dig==sha,(fn,dig,sha)
    os.replace(tmp,dst)
    print('DONE',fn,n,'bytes',round(time.time()-t0,1),'s sha ok',flush=True)
def main():
    V3.mkdir(parents=True,exist_ok=True); SHM.parent.mkdir(parents=True,exist_ok=True)
    # copy v3 metadata
    for fn in ['README.md','config.json','quantization_config.json','model.safetensors.index.json']:
        shutil.copyfile(META/fn, V3/fn)
    # symlink all other v2 small files
    special={'model-00001-of-00002.safetensors','model-00002-of-00002.safetensors','ngram_embedding.safetensors',
             'README.md','config.json','quantization_config.json','model.safetensors.index.json'}
    for p in V2.iterdir():
        if p.name in special or p.name=='.cache': continue
        dst=V3/p.name
        if dst.exists() or dst.is_symlink(): continue
        os.symlink(str(p.resolve()), str(dst))
    for fn,(sha,dst) in FILES.items():
        dl(fn,sha,dst)
    ng=V3/'ngram_embedding.safetensors'
    if ng.exists() or ng.is_symlink(): ng.unlink()
    os.symlink(str(SHM), str(ng))
    print('V3 MODEL READY', V3, flush=True)
if __name__=='__main__': main()
