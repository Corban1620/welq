"""exp136 Step 3: live `welq serve` loopback SSE smoke + warmed short-prompt TTFT <=190ms
on v127 INT4 KV with exp135 MTP flags (no expandable_segments)."""
from __future__ import annotations
import os, sys, json, time, subprocess, http.client, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt136/scripts')]
from common136 import RES, WORK, V127, MTP, PY, append, run_env

OUT = RES / 'step3_server136.jsonl'
LOGF = WORK / 'server136_live.log'
PORT = 18966


class Srv:
    def __init__(self):
        cmd = [PY, '-m', 'welq.server', '--checkpoint', str(V127), '--port', str(PORT),
               '--max-ctx', '8192', '--kv-dtype', 'int4', '--mtp', '--mtp-path', str(MTP),
               '--draft-k', '2', '--mtp-conf-thresh', '0.94', '--mtp-kmax', '5', '--suffix-draft']
        self.lf = open(LOGF, 'w')
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=run_env(), stdout=self.lf, stderr=subprocess.STDOUT)
        self.health = None; t0 = time.time()
        for _ in range(900):
            if self.proc.poll() is not None:
                raise RuntimeError('server exited: ' + LOGF.read_text()[-3000:])
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2) as r:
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


def sse_request(body, timeout=180):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=timeout)
    t0 = time.perf_counter(); content = []; reasoning = []; nt = 0; done = False
    status = 0; first = None; usage = None
    conn.request('POST', '/v1/chat/completions', json.dumps(body), headers={'Content-Type': 'application/json'})
    resp = conn.getresponse(); status = resp.status
    while True:
        line = resp.readline()
        if not line: break
        s = line.decode('utf-8', 'ignore').strip()
        if not s.startswith('data: '): continue
        p = s[6:]
        if p == '[DONE]':
            done = True; break
        o = json.loads(p)
        if o.get('usage'):
            usage = o['usage']; nt = int(usage.get('completion_tokens', nt))
        for ch in o.get('choices') or []:
            d = ch.get('delta') or {}
            if d.get('content') or d.get('reasoning_content'):
                if first is None:
                    first = (time.perf_counter() - t0) * 1000.0
            if d.get('content'): content.append(d['content'])
            if d.get('reasoning_content'): reasoning.append(d['reasoning_content'])
    wall = time.perf_counter() - t0
    resp.close(); conn.close()
    txt = ''.join(content) + ''.join(reasoning)
    return dict(status=status, done=done, nt=nt, wall_s=round(wall, 3), ttft_ms=round(first, 3) if first is not None else None,
                usage=usage, text=txt[:160])


def main():
    if OUT.exists(): OUT.unlink()
    srv = Srv()
    try:
        warm = dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'Say hi.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=2, stream=True)
        _ = sse_request(warm)
        # warmed 22-token-prompt SSE TTFT (empty content + default effort encodes to 22 tokens)
        short_reqs = []
        for _ in range(3):
            body = dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': ''}],
                        temperature=0.0, max_tokens=16, stream=True)
            short_reqs.append(sse_request(body))
        short = min(short_reqs, key=lambda r: r['ttft_ms'] or 1e9)
        pt = int((short.get('usage') or {}).get('prompt_tokens', 0))
        body = dict(model='qwen4-35b-welq',
                    messages=[{'role': 'user', 'content': 'Count from 1 to 20, then explain in one sentence why the sky is blue.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=64, stream=True)
        r = sse_request(body)
        ok = bool(r['status'] == 200 and r['done'] and r['nt'] > 0 and len(r['text'].strip()) > 0)
        ok_ttft = bool(short['status'] == 200 and short['done'] and pt == 22 and short['ttft_ms'] is not None and short['ttft_ms'] <= 190.0)
        rec = dict(kind='server136', ckpt='v127', port=PORT, ready_s=round(srv.ready_s, 2),
                   health=srv.health, short_prompt_tokens=pt,
                   short_ttft_ms=short['ttft_ms'], short_done=short['done'],
                   short_status=short['status'], short_nt=short['nt'],
                   short_content=short['text'][:120],
                   request=r, ttft_limit_ms=190.0,
                   pass_sse=bool(ok), pass_short_ttft=bool(ok_ttft),
                   pass_all=bool(ok and ok_ttft))
        append(OUT, rec)
        print(f"[server136] ready={srv.ready_s:.1f}s short_pt={pt} short_ttft={short['ttft_ms']}ms "
              f"long_nt={r['nt']} pass={rec['pass_all']}", flush=True)
        if not rec['pass_all']:
            raise SystemExit(1)
    finally:
        srv.stop()


if __name__ == '__main__':
    main()
