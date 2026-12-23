"""exp145 Step 6: live `welq serve --spec-mode dspine2 --engram-offload ram`
SSE loopback validation: HTTP 200, warmed TTFT, streamed tok/s."""
from __future__ import annotations
import os, sys, json, time, subprocess, argparse, signal
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt' / 'exp_opt147' / 'scripts'))
import common147 as _C
from common147 import RES, WORK, V127, PY, PYDEPS, append, run_env
DSPINE_PACKED = _C.DSPINE_INT8
import urllib.request, urllib.error


def get_health(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as r:
            return r.status, r.read().decode('utf-8', 'replace')
    except Exception as e:
        return None, str(e)


def stream_chat(port, prompt, max_tokens=32, seed=145, timeout=300):
    body = {
        'model': 'welq',
        'messages': [{'role': 'user', 'content': prompt}],
        'stream': True,
        'stream_options': {'include_usage': True},
        'max_tokens': int(max_tokens),
        'temperature': 1.0,
        'top_p': 0.95,
        'seed': int(seed),
        'reasoning_effort': 'off',
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=data,
                                 headers={'Content-Type': 'application/json'}, method='POST')
    t0 = time.perf_counter(); first_t = None; chunks = 0; usage = None; content = ''
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw in resp:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            chunks += 1
            if obj.get('usage'):
                usage = obj['usage']
            for ch in obj.get('choices') or []:
                d = ch.get('delta') or {}
                txt = d.get('content') or d.get('reasoning_content') or ''
                if d.get('tool_calls'):
                    txt = txt + 'tool'
                if txt:
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    content += txt
    total = time.perf_counter() - t0
    comp = int(usage.get('completion_tokens', 0)) if usage else 0
    return dict(status=status, ttft_ms=round((first_t or total) * 1000.0, 3),
                total_ms=round(total * 1000.0, 3), completion_tokens=comp,
                stream_tok_s=round(comp / max(total, 1e-9), 3),
                stream_tok_s_after_ttft=round(comp / max(total - (first_t or 0.0), 1e-9), 3),
                chunks=chunks, usage=usage, content=content[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=14645)
    ap.add_argument('--max-ctx', type=int, default=4096)
    ap.add_argument('--tokens', type=int, default=32)
    args = ap.parse_args()
    out_path = RES / 'step4_server147.jsonl'
    log_path = WORK / 'server147.log'
    env = run_env()
    # tokenizer-only deps (tiktoken/xgrammar) live in the pinned pydeps directory
    _pp = str(PYDEPS)
    env['PYTHONPATH'] = _pp + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['WELQ_TOKENIZER_DEPS'] = _pp
    env['WELQ_VERIFY_EAGER'] = '1'
    cmd = [PY, '-u', '-m', 'welq.cli', 'serve', '--checkpoint', str(V127),
           '--spec-mode', 'dspine2', '--dspine2-path', str(DSPINE_PACKED),
           '--engram-offload', 'ram', '--kv-dtype', 'int4', '--max-ctx', str(args.max_ctx),
           '--host', '127.0.0.1', '--port', str(args.port)]
    logf = open(log_path, 'w')
    t_launch = time.perf_counter()
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT)
    rec = dict(kind='server147', cmd=cmd, port=args.port)
    try:
        ready = False; st = None; body = ''
        for _ in range(180):
            if p.poll() is not None:
                break
            st, body = get_health(args.port)
            if st == 200:
                ready = True; break
            time.sleep(0.5)
        rec['ready'] = ready; rec['health'] = body[:200]; rec['load_s'] = round(time.perf_counter() - t_launch, 2)
        assert ready, f'server not ready; log tail={open(log_path).read()[-1200:]}'
        # warmup
        w = stream_chat(args.port, 'Say hello in one short sentence.', max_tokens=8, seed=144)
        # warmed benchmark request
        b = stream_chat(args.port, 'Write a short Python function that returns the factorial of n, with a one-line docstring and a usage example.', max_tokens=args.tokens, seed=145)
        st2, body2 = get_health(args.port)
        rec.update(warmed_health=body2[:200], warmup=w, bench=b,
                   warmed_ttft_ms=b['ttft_ms'], warmed_stream_tok_s=b['stream_tok_s'],
                   pass_http=bool(b['status'] == 200),
                   pass_ttft=bool(b['ttft_ms'] <= 180.0),
                   pass_all=bool(b['status'] == 200 and b['ttft_ms'] <= 180.0 and b['completion_tokens'] >= 8 and st2 == 200))
        append(out_path, rec)
        print('[server147]', {k: rec[k] for k in ('ready','load_s','warmed_ttft_ms','warmed_stream_tok_s','pass_all')}, flush=True)
    finally:
        try:
            p.send_signal(signal.SIGTERM)
            p.wait(timeout=10)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        logf.close()


if __name__ == '__main__':
    main()
