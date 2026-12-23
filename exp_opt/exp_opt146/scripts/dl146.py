import os,sys,urllib.request,shutil,time
from pathlib import Path
def dl(repo, path, dest):
    url=f'https://huggingface.co/{repo}/resolve/main/{path}'
    dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size>0: return dest
    tmp=dest.with_suffix(dest.suffix+'.part')
    t0=time.time(); n=0
    with urllib.request.urlopen(url, timeout=180) as r, open(tmp,'wb') as f:
        while True:
            b=r.read(1024*1024)
            if not b: break
            f.write(b); n+=len(b)
    tmp.rename(dest)
    print(f'dl {path} {n/2**20:.1f}MiB {n/2**20/max(time.time()-t0,1e-6):.1f}MiB/s',flush=True)
if __name__=='__main__':
    repo=sys.argv[1]
    for p in sys.argv[2:]: dl(repo,p,Path('exp_opt/exp_opt146/work')/('ab_root' if 'abliter8' in repo else 'src_root')/p)
