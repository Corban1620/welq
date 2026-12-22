"""exp143 Step2: live `welq serve --offload hybrid --vram-budget-gb 8 --engram-offload nvme --engram-direct-io` SSE loopback."""
from __future__ import annotations
import os, sys, json, time, socket, subprocess, urllib.request, urllib.error
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import common143 as C

OUT = C.RES / 'step2_server143.jsonl'
PY = C.PY


def main():
    if OUT.exists():
        OUT.unlink()
    s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()
    md = str(C.MODEL_DIR)
    log = open(C.WORK / 'server143.log', 'w')
    env = os.environ.copy()
    env['WELQ_TOKENIZER_DEPS'] = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env.pop('HSA_OVERRIDE_GFX_VERSION', None)
    cmd = [PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(C.V127),
           '--model-dir', md, '--host', '127.0.0.1', '--port', str(port),
           '--max-ctx', '512', '--offload', 'hybrid', '--vram-budget-gb', '8',
           '--engram-offload', 'nvme', '--engram-direct-io']
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    ok_health = False; t0 = time.time()
    try:
        for _ in range(120):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                    if r.status == 200:
                        ok_health = True; break
            except Exception:
                time.sleep(0.5)
        rec = dict(kind='server_sse_143', health=ok_health,
                   startup_s=round(time.time() - t0, 2), port=port)
        if not ok_health:
            rec['pass'] = False; rec['server_exit'] = proc.poll()
            C.append(OUT, rec); print('[server]', rec, flush=True); return
        body = json.dumps(dict(model='qwen4-welq', messages=[{'role': 'user',
                            'content': 'Say hello in one short sentence.'}],
                            max_tokens=16, temperature=0.0, stream=True)).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                     data=body, headers={'Content-Type': 'application/json'})
        chunks = []; text = ''; done = False; status = 0; ttft = None
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    done = True; break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                chunks.append(obj)
                if ttft is None:
                    ttft = time.perf_counter() - t0
                for ch in obj.get('choices', []):
                    d = ch.get('delta') or {}
                    if d.get('content'):
                        text += d['content']
        elapsed = time.perf_counter() - t0
        rec.update(status=status, done=done, n_chunks=len(chunks), text=text[:200],
                   ttft_ms=(round(ttft * 1000, 1) if ttft is not None else None),
                   stream_s=round(elapsed, 3),
                   pass_=bool(status == 200 and done and len(chunks) > 0))
        rec['pass'] = rec.pop('pass_')
        C.append(OUT, rec); print('[server]', rec, flush=True)
    finally:
        try:
            proc.terminate(); proc.wait(timeout=10)
        except Exception:
            try: proc.kill()
            except Exception: pass
        log.close()


if __name__ == '__main__':
    main()
