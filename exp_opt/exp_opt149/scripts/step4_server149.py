"""exp149 Step 4: live `welq serve` SSE smoke for each new zero-pickle tier."""
from __future__ import annotations
import os, sys, json, time, subprocess, http.client, urllib.request, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import common149 as C

PY = C.PY
PORT_BASE = 18990


class Srv:
    def __init__(self, ckpt, port, logf, head_alias=False):
        env = os.environ.copy()
        env['PYTORCH_CUDA_ALLOC_CONF'] = ''
        env.pop('HSA_OVERRIDE_GFX_VERSION', None)
        env['PYTHONPATH'] = str(ROOT / 'exp_opt/exp_opt115/work/pydeps') + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        cmd = [PY, '-m', 'welq.server', '--checkpoint', str(ckpt), '--port', str(port),
               '--model-dir', str(C.TOKDIR),
               '--max-ctx', '8192', '--kv-dtype', 'int4', '--engram-offload', 'ram']
        if head_alias: cmd.append('--prefill-head-alias')
        self.lf = open(logf, 'w')
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=self.lf, stderr=subprocess.STDOUT)
        self.health = None; t0 = time.time()
        for _ in range(1800):
            if self.proc.poll() is not None:
                raise RuntimeError('server exited: ' + Path(logf).read_text()[-3000:])
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                    self.health = json.loads(r.read())
                self.ready_s = time.time() - t0; break
            except Exception:
                time.sleep(0.25)
        assert self.health is not None

    def stop(self):
        try: self.proc.terminate(); self.proc.wait(timeout=20)
        except Exception:
            try: self.proc.kill()
            except Exception: pass
        try: self.lf.close()
        except Exception: pass


def sse_request(port, body, timeout=180):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    t0 = time.perf_counter(); content = []; reasoning = []; nt = 0; done = False; first = None; usage = None
    conn.request('POST', '/v1/chat/completions', json.dumps(body), headers={'Content-Type': 'application/json'})
    resp = conn.getresponse(); status = resp.status
    while True:
        line = resp.readline()
        if not line: break
        s = line.decode('utf-8', 'ignore').strip()
        if not s.startswith('data: '): continue
        p = s[6:]
        if p == '[DONE]': done = True; break
        o = json.loads(p)
        if o.get('usage'):
            usage = o['usage']; nt = int(usage.get('completion_tokens', nt))
        for ch in o.get('choices') or []:
            d = ch.get('delta') or {}
            if d.get('content') or d.get('reasoning_content'):
                if first is None: first = (time.perf_counter() - t0) * 1000.0
            if d.get('content'): content.append(d['content'])
            if d.get('reasoning_content'): reasoning.append(d['reasoning_content'])
    wall = time.perf_counter() - t0
    resp.close(); conn.close()
    txt = ''.join(content) + ''.join(reasoning)
    return dict(status=status, done=done, nt=nt, wall_s=round(wall, 3),
                ttft_ms=round(first, 3) if first is not None else None,
                tok_s=round(nt / wall, 2) if wall > 0 else 0.0, usage=usage, text=txt[:240])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.25', '3.0'], required=True)
    ap.add_argument('--port', type=int, default=None)
    args = ap.parse_args()
    tag = '225' if args.tier == '2.25' else '30'
    ckpt = C.CKPT_225 if args.tier == '2.25' else C.CKPT_30
    out = C.RES / f'step4_server_{tag}.jsonl'
    if out.exists(): out.unlink()
    port = args.port or (PORT_BASE + (0 if args.tier == '2.25' else 1))
    logf = C.WORK / f'server149_{tag}.log'
    srv = Srv(ckpt, port, logf, head_alias=(args.tier == '3.0'))
    try:
        warm = dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'Say hi.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=2, stream=True)
        _ = sse_request(port, warm)
        body = dict(model='qwen4-35b-welq',
                    messages=[{'role': 'user', 'content': 'Count from 1 to 20, then explain in one sentence why the sky is blue.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=64, stream=True)
        r = sse_request(port, body)
        h = srv.health
        ok = bool(r['status'] == 200 and r['done'] and r['nt'] > 0 and len(r['text'].strip()) > 0)
        rec = dict(kind='server149', tier=args.tier, ckpt=str(ckpt), port=port,
                   ready_s=round(srv.ready_s, 2), health=h, request=r,
                   pass_sse=ok, ttft_ms=r['ttft_ms'], tok_s=r['tok_s'])
        C.append(out, rec)
        print(f'[server149:{tag}] ready {srv.ready_s:.1f}s nt {r["nt"]} tok/s {r["tok_s"]} TTFT {r["ttft_ms"]} pass {ok}', flush=True)
        if not ok: raise SystemExit(1)
    finally:
        srv.stop()


if __name__ == '__main__':
    main()
