"""exp135 Step 3: live v127 SSE loopback smoke with new MTP flags
(--mtp --mtp-conf-thresh 0.94 --mtp-kmax 5 --suffix-draft)."""
from __future__ import annotations
import os, sys, json, time, subprocess, http.client, urllib.request
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt135/scripts')]
from common135 import RES, WORK, V127, MTP, PY, append
from common135 import run_env

OUT = RES / 'step3_server135.jsonl'
LOGF = WORK / 'server135_live.log'
PORT = 18945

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
    t0 = time.perf_counter(); content=[]; reasoning=[]; nt=0; done=False; status=0
    conn.request('POST', '/v1/chat/completions', json.dumps(body), headers={'Content-Type':'application/json'})
    resp = conn.getresponse(); status = resp.status
    while True:
        line = resp.readline()
        if not line: break
        s = line.decode('utf-8','ignore').strip()
        if not s.startswith('data: '): continue
        p = s[6:]
        if p == '[DONE]': done=True; break
        o = json.loads(p)
        if o.get('usage'): nt = int(o['usage'].get('completion_tokens', nt))
        ch = (o.get('choices') or [{}])[0]
        d = ch.get('delta') or {}
        if d.get('content'): content.append(d['content'])
        if d.get('reasoning_content'): reasoning.append(d['reasoning_content'])
    wall = time.perf_counter() - t0
    resp.close(); conn.close()
    txt = ''.join(content) + ''.join(reasoning)
    return dict(status=status, done=done, nt=nt, wall_s=round(wall,3),
                tok_s=round(nt/wall, 2) if wall > 0 else 0.0, text=txt[:160])

def main():
    if OUT.exists(): OUT.unlink()
    srv = Srv()
    try:
        # warmup request
        warm = dict(model='qwen4-35b-welq', messages=[{'role':'user','content':'Say hi.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=2, stream=True)
        _ = sse_request(warm)
        body = dict(model='qwen4-35b-welq',
                    messages=[{'role':'user','content':'Count from 1 to 20, then explain in one sentence why the sky is blue.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=64, stream=True)
        r = sse_request(body)
        ok = bool(r['status'] == 200 and r['done'] and r['nt'] > 0 and len(r['text'].strip()) > 0)
        rec = dict(kind='server135', ckpt='v127', port=PORT, ready_s=round(srv.ready_s,2),
                   health=srv.health, flags=dict(mtp=True, draft_k=2, mtp_conf_thresh=0.94,
                   mtp_kmax=5, suffix_draft=True), request=r, pass_all=ok)
        append(OUT, rec)
        print('SERVER135', json.dumps({k:rec[k] for k in ('ready_s','pass_all')}, sort_keys=True), flush=True)
        if not ok: raise SystemExit(1)
    finally:
        srv.stop()

if __name__ == '__main__':
    main()
