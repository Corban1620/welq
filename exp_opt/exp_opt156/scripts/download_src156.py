"""Parallel range downloader for source HF shards, resumable, size-verified."""
import os,sys,json,time,threading,urllib.request,concurrent.futures
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
SRC='mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF'
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
WORK=ROOT/'exp_opt/exp_opt156/work'; OUT=WORK/'src_shards'; OUT.mkdir(parents=True,exist_ok=True)
LOGP=WORK/'download_src.log'
files=[('model.safetensors.index.json',140992),('tekken.json',33528416),('tokenizer.json',22176222),
       ('config.json',3408),('configuration_nemochonk.py',9549),('modeling_nemochonk.py',46944),
       ('generation_config.json',168),('chat_template.jinja',3117),('tokenizer_config.json',237),
       ('tekken.json',33528416)] + [(f'model-{i:05d}-of-00014.safetensors',s) for i,s in enumerate(
           [4987898682,4998161486,4205261518,4278191408,4278191408,4278191416,4278191416,4278191416,4278191416,4278191416,4278191416,4278191416,4278191416,4278191416],1)]
CHUNK=64*1024*1024

def log(s):
    with open(LOGP,'a') as f: f.write(f'{time.strftime("%H:%M:%S")} {s}\n')

def dl_file(name,size,threads=8):
    path=OUT/name
    if path.exists() and path.stat().st_size==size:
        return path
    url=f'https://huggingface.co/{SRC}/resolve/main/{name}'
    # probe range support / actual size
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    # use sparse file and preallocate
    with open(tmp,'wb') as f: f.truncate(size)
    ranges=[]; s=0
    while s<size:
        e=min(size-1,s+CHUNK-1); ranges.append((s,e)); s=e+1
    log(f'START {name} size={size} chunks={len(ranges)}')
    t0=time.time(); done=0; lock=threading.Lock()
    def fetch(rng):
        a,b=rng; last=None
        for att in range(8):
            try:
                req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}'})
                with urllib.request.urlopen(req,timeout=180) as r:
                    data=bytearray()
                    while True:
                        x=r.read(1024*1024)
                        if not x: break
                        data.extend(x)
                if len(data)!=b-a+1: raise IOError(f'len {len(data)} != {b-a+1}')
                with lock:
                    with open(tmp,'r+b') as f:
                        f.seek(a); f.write(data)
                return len(data)
            except Exception as e:
                last=e; time.sleep(1+att)
        raise RuntimeError(f'chunk {a}-{b} failed {last}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        futs=[ex.submit(fetch,x) for x in ranges]
        for fu in concurrent.futures.as_completed(futs):
            done += fu.result()
            if done%(CHUNK*4)<CHUNK or done==size:
                log(f'PROGRESS {name} {done/2**20:.0f}/{size/2**20:.0f} MiB {(done/2**20)/max(time.time()-t0,1e-6):.1f} MiB/s')
    if tmp.stat().st_size!=size: raise RuntimeError('size mismatch')
    tmp.rename(path)
    log(f'DONE {name} {size} {(size/2**20)/max(time.time()-t0,1e-6):.1f} MiB/s total {time.time()-t0:.1f}s')
    return path

def main():
    log(f'BEGIN diskfree {os.statvfs(str(OUT)).f_bavail*os.statvfs(str(OUT)).f_frsize/2**30:.2f}')
    seen=set()
    for name,size in files:
        if name in seen: continue
        seen.add(name)
        dl_file(name,size)
    log(f'ALL_DONE diskfree {os.statvfs(str(OUT)).f_bavail*os.statvfs(str(OUT)).f_frsize/2**30:.2f}')
if __name__=='__main__': main()
