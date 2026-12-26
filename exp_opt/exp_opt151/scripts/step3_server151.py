"""exp140 Step 3: live welq serve loopback on exp140 ckpt (warm TTFT <=350 ms gate)."""
from __future__ import annotations
import os, sys, json, time, socket, subprocess, urllib.request, urllib.error, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import common151 as C


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


def http_json(url, obj=None, timeout=120):
    data = None if obj is None else json.dumps(obj).encode()
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def http_sse(url, obj, timeout=120):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter(); ttft = None; chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data: '):
                continue
            payload = line[6:]
            if payload == '[DONE]':
                break
            if ttft is None:
                ttft = time.perf_counter() - t0
            chunks.append(json.loads(payload))
    return chunks, ttft


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    args = ap.parse_args(); tier = args.tier; ckpt = C.CKPT[tier]
    out = C.RES / f'step3_server_{tier}.jsonl'
    if out.exists(): out.unlink()
    port = free_port()
    env = os.environ.copy(); env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env['WELQ_NEMOTRON_BUILD_DIR'] = str(C.NEMO_BUILD)
    cmd = [C.PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(ckpt),
           '--host', '127.0.0.1', '--port', str(port), '--max-ctx', '4096']
    logf = open(C.WORK / f'server151_{tier}.log', 'w')
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time(); health = None
        while time.time() - t0 < 600:
            try:
                st, h = http_json(f'http://127.0.0.1:{port}/health', timeout=2)
                health = h; break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError('server exited early')
                time.sleep(1.0)
        assert health is not None and health.get('status') == 'ok'
        msgs = [{'role': 'user', 'content': 'Say hello in exactly five words.'}]
        req = dict(model='nemotron-cascade3-30b-welq', messages=msgs, max_tokens=16, temperature=0.0)
        st_ns, ns = http_json(f'http://127.0.0.1:{port}/v1/chat/completions', req)
        assert st_ns == 200 and ns['choices'][0]['message']['content']
        chunks, ttft1 = http_sse(f'http://127.0.0.1:{port}/v1/chat/completions', dict(req, stream=True))
        text = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks if c.get('choices'))
        chunks2, ttft2 = http_sse(f'http://127.0.0.1:{port}/v1/chat/completions', dict(req, stream=True))
        text2 = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks2 if c.get('choices'))
        rec = dict(kind='server151', tier=tier, pass_health=True, pass_nostream=bool(len(ns['choices'][0]['message']['content']) > 0),
                   pass_sse=bool(len(text) > 0 and len(chunks) > 1),
                   nonstream_content=ns['choices'][0]['message']['content'],
                   sse_content=text, sse_content2=text2,
                   ttft_cold_s=round(ttft1, 4), ttft_warm_s=round(ttft2, 4),
                   pass_ttft=bool(ttft2 <= 0.26))
        C.append(out, rec)
        print('SERVER151', json.dumps(rec, sort_keys=True), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        logf.close()


if __name__ == '__main__':
    main()
