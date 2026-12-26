"""exp152 Step 4: live SSE server checks NemoChonk+lookup and Cascade3+lookup."""
from __future__ import annotations
import os, sys, json, time, socket, subprocess, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt153/scripts')]
import common153 as C

def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p

def http_json(url, obj=None, timeout=120):
    data = None if obj is None else json.dumps(obj).encode()
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())

def http_sse(url, obj, timeout=180):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter(); ttft = None; chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data: '): continue
            payload = line[6:]
            if payload == '[DONE]': break
            if ttft is None: ttft = time.perf_counter() - t0
            chunks.append(json.loads(payload))
    return chunks, ttft

def run_one(out, name, ckpt, extra, timeout=600):
    port = free_port(); env = os.environ.copy()
    cmd = [C.PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(ckpt),
           '--host', '127.0.0.1', '--port', str(port), '--max-ctx', '2048', '--lookup'] + extra
    logp = C.WORK / f'server153_{name}.log'; logf = open(logp, 'w')
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time(); health = None
        while time.time() - t0 < timeout:
            try:
                st, h = http_json(f'http://127.0.0.1:{port}/health', timeout=3)
                if h.get('status') == 'ok' or 'model' in h:
                    health = h; break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f'server exited early rc={proc.returncode} log={logp}')
            time.sleep(1.0)
        if health is None: raise RuntimeError('health timeout')
        msgs = [{'role': 'user', 'content': 'Say hello in exactly five words.'}]
        req = dict(model=name, messages=msgs, max_tokens=16, temperature=0.0)
        st_ns, ns = http_json(f'http://127.0.0.1:{port}/v1/chat/completions', req, timeout=180)
        chunks, ttft = http_sse(f'http://127.0.0.1:{port}/v1/chat/completions', dict(req, stream=True), timeout=180)
        def _delta(c):
            ch = c.get('choices') or []
            if not ch: return ''
            return (ch[0].get('delta') or {}).get('content', '') or ''
        text = ''.join(_delta(c) for c in chunks)
        content = ns['choices'][0]['message'].get('content', '')
        rec = dict(kind='server153', name=name, health_ok=bool(health.get('status') == 'ok' or 'model' in health),
                   lookup_enabled=health.get('lookup_enabled'),
                   health=health, pass_health=True,
                   pass_nostream=bool(len(content) > 0), nonstream_content=content[:200],
                   pass_sse=bool(len(text) > 0 and len(chunks) > 1), sse_content=text[:200],
                   n_chunks=len(chunks), ttft_s=round(ttft or -1, 4),
                   load_or_wait_s=round(time.time() - t0, 1), server_log=str(logp))
        C.append(out, rec); print('[server153]', name, rec, flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        logf.close()

def main():
    out = C.RES / 'step4_server153.jsonl'; out.unlink(missing_ok=True)
    run_one(out, 'nemochonk_dmtp5_lookup', C.CKPT146,
            ['--offload', 'hybrid', '--vram-budget-gb', '14'])
    run_one(out, 'cascade3_lookup', C.FROZEN141, [])

if __name__ == '__main__': main()
