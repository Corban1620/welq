"""exp154 Step 4: live welq serve --offload hybrid SSE loopback on NemoChonk v146."""
from __future__ import annotations
import os, sys, json, time, socket, subprocess, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt154/scripts')]
import common154 as C

def free_port():
    s=socket.socket(); s.bind(('127.0.0.1',0)); p=s.getsockname()[1]; s.close(); return p
def http_json(url,obj=None,timeout=180):
    data=None if obj is None else json.dumps(obj).encode()
    req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r: return r.status,json.loads(r.read().decode())
def http_sse(url,obj,timeout=180):
    data=json.dumps(obj).encode(); req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    t0=time.perf_counter(); ttft=None; chunks=[]
    with urllib.request.urlopen(req,timeout=timeout) as r:
        for raw in r:
            line=raw.decode('utf-8').strip()
            if not line.startswith('data: '): continue
            payload=line[6:]
            if payload=='[DONE]': break
            if ttft is None: ttft=time.perf_counter()-t0
            chunks.append(json.loads(payload))
    return chunks,ttft

def main():
    out=C.RES/'step4_server154.jsonl'; out.unlink(missing_ok=True)
    port=free_port(); env=os.environ.copy(); env['MALLOC_ARENA_MAX']='1'; env['WELQ_OFFLOAD_MARGIN_MB']='512'
    cmd=[C.PY,'-m','welq.cli','serve','--checkpoint',str(C.CKPT146),'--host','127.0.0.1',
         '--port',str(port),'--max-ctx','2048','--offload','hybrid','--vram-budget-gb','13.0']
    logp=C.WORK/'server154.log'; logf=open(logp,'w')
    proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=logf,stderr=subprocess.STDOUT)
    try:
        t0=time.time(); health=None
        while time.time()-t0<600:
            try:
                st,h=http_json(f'http://127.0.0.1:{port}/health',timeout=3)
                if h.get('status')=='ok': health=h; break
            except Exception:
                if proc.poll() is not None: raise RuntimeError(f'server exited {proc.returncode} {logp}')
            time.sleep(1)
        assert health is not None
        req=dict(model='nemochonk',messages=[{'role':'user','content':'Say hello in exactly five words.'}],max_tokens=16,temperature=0.0)
        st_ns,ns=http_json(f'http://127.0.0.1:{port}/v1/chat/completions',req)
        chunks,ttft=http_sse(f'http://127.0.0.1:{port}/v1/chat/completions',dict(req,stream=True))
        def delta(c):
            ch=c.get('choices') or []
            return (ch[0].get('delta') or {}).get('content','') if ch else ''
        text=''.join(delta(c) for c in chunks)
        content=ns['choices'][0]['message'].get('content','')
        rec=dict(kind='server154',name='nemochonk_offload_hybrid',health_ok=True,pass_health=True,
                 pass_nostream=bool(content),nonstream_content=content[:200],pass_sse=bool(text and len(chunks)>1),
                 sse_content=text[:200],n_chunks=len(chunks),ttft_s=round(ttft or -1,4),
                 health=health,server_log=str(logp))
        C.append(out,rec); print('[server154]',rec,flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        logf.close()

if __name__=='__main__': main()
