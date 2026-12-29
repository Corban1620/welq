"""exp158 Step 4: live welq serve SSE/non-stream loopback test for each tier."""
from __future__ import annotations
import os, sys, json, time, subprocess, socket, urllib.request, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts')]
import common158 as C
PY = C.PY


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def post_chat(port, messages, max_tokens, stream=True, timeout=900):
    body = dict(model='nemochonk-nano-95b-welq', messages=messages, max_tokens=max_tokens,
                temperature=0.0, stream=stream)
    data = json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=data,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time(); first = None; chunks = []; parts = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        status = getattr(r, 'status', 200)
        if stream:
            while True:
                line = r.readline()
                if not line: break
                s = line.decode('utf-8', 'replace').strip()
                if not s.startswith('data:'): continue
                payload = s[5:].strip()
                if payload == '[DONE]':
                    chunks.append('[DONE]'); break
                try: obj = json.loads(payload)
                except Exception: continue
                if first is None: first = time.time()
                chunks.append(obj)
                try:
                    d = obj['choices'][0].get('delta', {})
                    if d.get('content'): parts.append(d['content'])
                except Exception:
                    pass
        else:
            raw = r.read().decode(); obj = json.loads(raw)
            parts.append(obj['choices'][0]['message'].get('content', ''))
    wall = time.time() - t0
    return dict(status=status, stream=stream, wall_s=round(wall, 3),
                ttft_s=round((first - t0) if first else wall, 3), n_chunks=len(chunks),
                has_done=bool(chunks and chunks[-1] == '[DONE]') if stream else None,
                text=''.join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    args = ap.parse_args(); tier = args.tier
    out = C.RES / 'step4_server158.jsonl'
    port = free_port(); ckpt = C.CKPT[tier]
    log = C.WORK / f'server158_{C.TAG[tier]}.log'
    cmd = [PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(ckpt), '--model-dir', str(ckpt),
           '--offload', os.environ.get('WELQ_OFFLOAD_MODE','tiered'), '--vram-budget-gb', '14',
           '--ram-budget-gb', str(os.environ.get('WELQ_RAM_BUDGET_GB','32.0')),
           '--host', '127.0.0.1', '--port', str(port), '--max-ctx', '512', '--kv-dtype', 'bf16',
           '--default-max-tokens', '32', '--max-tokens', '64', '--lookup']
    if os.environ.get('WELQ_OFFLOAD_EXPERTS'):
        cmd += ['--offload-experts', os.environ['WELQ_OFFLOAD_EXPERTS']]
    t0 = time.time()
    with open(log, 'w') as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False; h = None
        for _ in range(360):
            if proc.poll() is not None:
                raise RuntimeError('server exited: ' + open(log).read()[-2000:])
            try:
                h = get_json(f'http://127.0.0.1:{port}/health', timeout=5); ready = True; break
            except Exception:
                time.sleep(1.0)
        assert ready, 'server did not become ready'
        load_s = round(time.time() - t0, 2)
        messages = [{'role': 'user', 'content': 'What is 2 + 2? Answer briefly.'}]
        ss = post_chat(port, messages, 16, stream=True)
        ns = post_chat(port, messages, 16, stream=False)
        h1 = get_json(f'http://127.0.0.1:{port}/health')
        status = 'PASS' if (ss['status'] == 200 and ns['status'] == 200 and ss['n_chunks'] > 1
                            and ss['has_done'] and len(ss['text']) > 0 and len(ns['text']) > 0) else 'FAIL'
        rec = dict(kind='server158', tier=tier, port=port, ready=True, load_s=load_s,
                   health0=h, lookup_enabled=bool(h.get('lookup_enabled')),
                   sse=ss, nonstream=ns, health1=h1,
                   server_rss_gib=h1.get('rss_gib'),
                   vram_peak_reserved_gib=(h1.get('vram') or {}).get('peak_reserved'),
                   status=status, server_log=str(log))
        C.append(out, rec)
        print('SERVER158', tier, status, 'ttft', ss['ttft_s'], 'chunks', ss['n_chunks'],
              'lookup', rec['lookup_enabled'], 'vram', h1.get('vram'), flush=True)
        if status != 'PASS': raise SystemExit(1)
    finally:
        proc.terminate()
        try: proc.wait(timeout=20)
        except Exception: proc.kill()


if __name__ == '__main__':
    main()
