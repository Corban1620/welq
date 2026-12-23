"""exp146 Step 4: live welq serve (--offload hybrid) health + SSE stream + non-stream test."""
from __future__ import annotations
import os, sys, json, time, subprocess, socket, urllib.request, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import common146 as C
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def rss_gib(pid):
    try:
        for l in open(f'/proc/{pid}/status'):
            if l.startswith('VmRSS:'):
                return int(l.split()[1]) / 1024.0 / 1024.0
    except Exception:
        return 0.0
    return 0.0


def post_chat(port, messages, max_tokens, stream=True):
    body = dict(model='nemochonk-nano-95b-welq', messages=messages, max_tokens=max_tokens,
                temperature=0.0, stream=stream)
    data = json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=data,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time(); first = None; chunks = []; text_parts = []
    with urllib.request.urlopen(req, timeout=900) as r:
        ctype = r.headers.get('Content-Type', '')
        if stream:
            while True:
                line = r.readline()
                if not line: break
                s = line.decode('utf-8', 'replace').strip()
                if not s.startswith('data:'): continue
                payload = s[5:].strip()
                if payload == '[DONE]':
                    chunks.append('[DONE]'); break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if first is None: first = time.time()
                chunks.append(obj)
                try:
                    delta = obj['choices'][0].get('delta', {})
                    if delta.get('content'):
                        text_parts.append(delta['content'])
                except Exception:
                    pass
        else:
            raw = r.read().decode()
            obj = json.loads(raw)
            text_parts.append(obj['choices'][0]['message'].get('content', ''))
    wall = time.time() - t0
    return dict(status=getattr(r, 'status', 200), stream=stream, wall_s=round(wall, 3),
                ttft_s=round((first - t0) if first else wall, 3), n_chunks=len(chunks),
                has_done=bool(chunks and chunks[-1] == '[DONE]') if stream else None,
                text_text=''.join(text_parts), text=''.join(text_parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.RES / 'step4_engine_server146.jsonl'))
    ap.add_argument('--vram-budget-gb', type=float, default=14.0)
    args = ap.parse_args()
    port = free_port()
    log = C.WORK / 'server146.log'
    cmd = [PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(C.CKPT), '--model-dir', str(C.CKPT),
           '--offload', 'hybrid', '--vram-budget-gb', str(args.vram_budget_gb),
           '--host', '127.0.0.1', '--port', str(port), '--max-ctx', '512', '--kv-dtype', 'bf16',
           '--default-max-tokens', '32', '--max-tokens', '64']
    t0 = time.time()
    with open(log, 'w') as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError('server exited: ' + open(log).read()[-2000:])
            try:
                h = get_json(f'http://127.0.0.1:{port}/health', timeout=5)
                ready = True; break
            except Exception:
                time.sleep(1.0)
        assert ready, 'server did not become ready'
        load_s = round(time.time() - t0, 2)
        health0 = h
        models = get_json(f'http://127.0.0.1:{port}/v1/models')
        messages = [{'role': 'user', 'content': 'What is 2 + 2? Answer briefly.'}]
        ss = post_chat(port, messages, 16, stream=True)
        ns = post_chat(port, messages, 16, stream=False)
        health1 = get_json(f'http://127.0.0.1:{port}/health')
        rss = rss_gib(proc.pid)
        st = health1.get('offload', {})
        rec = dict(kind='server_sse146', port=port, ready=True, load_s=load_s,
                   health0=health0, models_n=len(models.get('data', [])),
                   sse=ss, nonstream=ns, health1=health1, server_rss_gib=round(rss, 3),
                   vram_peak_reserved_gib=health1.get('vram', {}).get('peak_reserved'),
                   adaptive_hit_pct=st.get('adaptive_hit_pct', 0.0),
                   status='PASS' if (ss['n_chunks'] > 1 and ss['has_done'] and len(ss['text']) > 0 and len(ns['text']) > 0) else 'FAIL')
        C.append(Path(args.out), rec)
        print('SERVER SSE146', rec['status'], 'ttft', ss['ttft_s'], 'chunks', ss['n_chunks'],
              'text', repr(ss['text'][:80]), 'vram', health1.get('vram'), flush=True)
        if rec['status'] != 'PASS': raise SystemExit(1)
    finally:
        proc.terminate()
        try: proc.wait(timeout=20)
        except Exception:
            proc.kill()


if __name__ == '__main__':
    main()
