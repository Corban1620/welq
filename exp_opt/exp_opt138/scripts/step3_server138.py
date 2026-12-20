"""exp138 Step 3: live `welq serve --dflash2 --engram-offload ram` SSE loopback (Muse)."""
from __future__ import annotations
import os, sys, json, time, subprocess, http.client, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import common138 as C

OUT = C.RES / 'step3_server138.jsonl'
LOGF = C.WORK / 'server138_live.log'
PORT = 18978
ASSIST = C.WORK / 'welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'


class Srv:
    def __init__(self):
        env = os.environ.copy()
        env.update(PYTORCH_CUDA_ALLOC_CONF='', WELQ_MUSE_BUILD_DIR=str(C.WORK / 'extbuild_muse138'),
                   WELQ_GEMV_BUILD_DIR=str(C.WORK / 'extbuild_gemv138'),
                   WELQ_VITERBI_BUILD_DIR=str(C.WORK / 'extbuild_viterbi138'),
                   WELQ_MUSE_MR_BUILD_DIR=str(C.WORK / 'extbuild_muse_mr138'),
                   WELQ_MUSE_ASSISTANT_PATH=str(ASSIST),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        cmd = [C.PY, '-m', 'welq.server', '--checkpoint', str(C.CKPT), '--port', str(PORT),
               '--max-ctx', '2048', '--kv-dtype', 'bf16', '--dflash2',
               '--dflash2-path', str(ASSIST), '--dspark-thresh', '0.3', '--engram-offload', 'ram']
        self.lf = open(LOGF, 'w')
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=self.lf, stderr=subprocess.STDOUT)
        self.health = None; t0 = time.time()
        for _ in range(4800):
            if self.proc.poll() is not None:
                raise RuntimeError('server exited: ' + LOGF.read_text()[-4000:])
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


def sse_request(body, timeout=600):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=timeout)
    t0 = time.perf_counter(); content=[]; reasoning=[]; nt=0; done=False; status=0; usage=None; first=None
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
        if o.get('usage'):
            usage = o['usage']; nt = int(usage.get('completion_tokens', nt))
        for ch in o.get('choices') or []:
            d = ch.get('delta') or {}
            if d.get('content') or d.get('reasoning_content'):
                if first is None: first = (time.perf_counter()-t0)*1000.0
            if d.get('content'): content.append(d['content'])
            if d.get('reasoning_content'): reasoning.append(d['reasoning_content'])
    wall = time.perf_counter()-t0
    resp.close(); conn.close()
    return dict(status=status, done=done, nt=nt, wall_s=round(wall,3),
                ttft_ms=round(first,3) if first is not None else None,
                tok_s=round(nt/wall,2) if wall>0 else 0.0, usage=usage,
                text=(''.join(content)+''.join(reasoning))[:160])


def main():
    if OUT.exists(): OUT.unlink()
    srv = Srv()
    try:
        warm = dict(model='muse-glimmer-30b-welq', messages=[{'role':'user','content':'Say hi.'}],
                    reasoning_effort='low', temperature=0.0, max_tokens=2, stream=True)
        _ = sse_request(warm)
        body = dict(model='muse-glimmer-30b-welq',
                    messages=[{'role':'user','content':'Count from 1 to 12, then explain in one sentence why the sky is blue.'}],
                    reasoning_effort='low', temperature=0.0, max_tokens=32, stream=True)
        r = sse_request(body)
        h = srv.health
        ok_health = bool(h.get('model_family') == 'muse_glimmer_dense' and
                         h.get('spec_mode') == 'dflash2' and h.get('dflash2') is True and
                         h.get('engram_offload') == 'ram')
        ok = bool(r['status'] == 200 and r['done'] and r['nt'] > 0 and len(r['text'].strip()) > 0 and ok_health)
        rec = dict(kind='server138', ckpt=str(C.CKPT), port=PORT, ready_s=round(srv.ready_s, 2),
                   health=h, flags=dict(dflash2=True, dspark_thresh=0.3, engram_offload='ram'),
                   request=r, pass_health=ok_health, pass_sse=bool(ok), pass_all=ok)
        C.append(OUT, rec)
        print('[server138] ready', round(srv.ready_s,1), 'spec', h.get('spec_mode'), 'dflash2', h.get('dflash2'),
              'engram', h.get('engram_offload'), 'nt', r['nt'], 'tok_s', r['tok_s'], 'pass', ok, flush=True)
        if not ok: raise SystemExit(1)
    finally:
        srv.stop()


if __name__ == '__main__':
    main()
