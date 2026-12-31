"""exp165 Step 3b: live Muse server spec-mode health/SSE + CLI spec-mode smoke."""
from __future__ import annotations
import os, sys, json, time, subprocess, http.client, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import common165 as C
import torch
OUT = C.RES / 'step3_server_cli165.jsonl'
LOGD = C.WORK / 'server_logs'; LOGD.mkdir(parents=True, exist_ok=True)
PORT = 18965


class Srv:
    def __init__(self, spec_mode, port=PORT):
        self.port = port
        env = os.environ.copy()
        env.update(PYTORCH_CUDA_ALLOC_CONF='', MALLOC_ARENA_MAX='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   WELQ_MUSE_BUILD_DIR=str(C.MUSE_BUILD),
                   WELQ_MUSE_WMMA_BUILD_DIR=str(C.WMAA_BUILD),
                   WELQ_MUSE_MR_BUILD_DIR=str(C.MR_BUILD),
                   WELQ_GEMV_BUILD_DIR=str(C.GEMV_BUILD),
                   WELQ_VITERBI_BUILD_DIR=str(C.VBUILD),
                   WELQ_MUSE_ASSISTANT_PATH=str(C.ASSIST))
        cmd = [C.PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(C.CKPT),
               '--port', str(port), '--max-ctx', '2048', '--kv-dtype', 'bf16',
               '--spec-mode', spec_mode, '--dflash2-path', str(C.ASSIST)]
        self.lf = open(LOGD / f'server_{spec_mode}.log', 'w')
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=self.lf, stderr=subprocess.STDOUT)
        self.health = None; t0 = time.time()
        for _ in range(6000):
            if self.proc.poll() is not None:
                self.lf.close()
                raise RuntimeError(f'server {spec_mode} exited: ' + (LOGD / f'server_{spec_mode}.log').read_text()[-3000:])
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                    self.health = json.loads(r.read())
                self.ready_s = time.time() - t0; break
            except Exception:
                time.sleep(0.25)
        assert self.health is not None

    def stop(self):
        try:
            self.proc.terminate(); self.proc.wait(timeout=20)
        except Exception:
            try: self.proc.kill()
            except Exception: pass
        try: self.lf.close()
        except Exception: pass


def sse_request(port, body, timeout=600):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    t0 = time.perf_counter(); content = []; nt = 0; done = False; status = 0; first = None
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
        if o.get('usage'): nt = int(o['usage'].get('completion_tokens', nt))
        for ch in o.get('choices') or []:
            d = ch.get('delta') or {}
            if d.get('content') or d.get('reasoning_content'):
                if first is None: first = (time.perf_counter() - t0) * 1000.0
            if d.get('content'): content.append(d['content'])
    wall = time.perf_counter() - t0
    resp.close(); conn.close()
    return dict(status=status, done=done, nt=nt, wall_s=round(wall, 3),
                ttft_ms=round(first, 3) if first is not None else None,
                tok_s=round(nt / wall, 2) if wall > 0 else 0.0,
                text=''.join(content)[:160])


def test_server(spec_mode, expected_resolved, expected_lookup, expected_dflash):
    port = PORT
    srv = Srv(spec_mode, port)
    try:
        h = srv.health
        ok_health = bool(h.get('status') == 'ok' and
                         h.get('requested_spec_mode') == spec_mode and
                         h.get('resolved_spec_mode') == expected_resolved and
                         bool(h.get('lookup_enabled')) == expected_lookup and
                         bool(h.get('dflash_loaded')) == expected_dflash and
                         h.get('raw_post_dflash_headroom_gib') is not None)
        warm = sse_request(port, dict(model='muse-glimmer-30b-welq',
                                      messages=[{'role': 'user', 'content': 'Say hi.'}],
                                      temperature=0.0, max_tokens=2, stream=True))
        body = dict(model='muse-glimmer-30b-welq',
                    messages=[{'role': 'user', 'content': 'Count from 1 to 10, then say done.'}],
                    temperature=0.0, max_tokens=16, stream=True)
        r = sse_request(port, body)
        ok_sse = bool(r['status'] == 200 and r['done'] and r['nt'] > 0 and len(r['text'].strip()) > 0)
        rec = dict(kind='server_modes165', spec_mode=spec_mode, port=port,
                   ready_s=round(srv.ready_s, 2), health=h, warm=warm, request=r,
                   pass_health=ok_health, pass_sse=ok_sse, pass_all=bool(ok_health and ok_sse))
        return rec
    finally:
        srv.stop()


def test_cli(spec_mode, expected_resolved):
    env = os.environ.copy()
    env.update(PYTORCH_CUDA_ALLOC_CONF='', MALLOC_ARENA_MAX='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               WELQ_MUSE_BUILD_DIR=str(C.MUSE_BUILD),
               WELQ_MUSE_WMMA_BUILD_DIR=str(C.WMAA_BUILD),
               WELQ_MUSE_MR_BUILD_DIR=str(C.MR_BUILD),
               WELQ_GEMV_BUILD_DIR=str(C.GEMV_BUILD),
               WELQ_VITERBI_BUILD_DIR=str(C.VBUILD),
               WELQ_MUSE_ASSISTANT_PATH=str(C.ASSIST))
    cmd = [C.PY, '-m', 'welq.cli', 'run', '--checkpoint', str(C.CKPT),
           '--spec-mode', spec_mode, '--dflash2-path', str(C.ASSIST),
           '--max-tokens', '8', '--max-ctx', '512', '--prompt', 'Say hello.']
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - t0
    txt = r.stdout + '\n' + r.stderr
    ok = bool(r.returncode == 0 and f'requested={spec_mode} resolved={expected_resolved}' in txt
              and 'response:' in txt)
    return dict(kind='cli_modes165', spec_mode=spec_mode, expected_resolved=expected_resolved,
                returncode=r.returncode, wall_s=round(wall, 2), ok=ok,
                tail='\n'.join(txt.strip().splitlines()[-12:]))


@torch.no_grad()
def main():
    out = OUT
    if out.exists(): out.unlink()
    all_ok = True
    for spec, res, lk, df in (('auto', 'dflash', True, True),
                              ('lookup', 'lookup', True, False),
                              ('off', 'off', False, False)):
        rec = test_server(spec, res, lk, df)
        C.append(out, rec); all_ok = all_ok and rec['pass_all']
        print('[server_cli165] server', spec, 'health', rec['pass_health'], 'sse', rec['pass_sse'],
              'ttft', rec['request']['ttft_ms'], 'tok/s', rec['request']['tok_s'], flush=True)
    for spec, res in (('auto', 'dflash'), ('lookup', 'lookup'), ('off', 'off')):
        rec = test_cli(spec, res)
        C.append(out, rec); all_ok = all_ok and rec['ok']
        print('[server_cli165] cli', spec, 'ok', rec['ok'], 'wall', rec['wall_s'], flush=True)
    C.append(out, dict(kind='server_cli_summary165', pass_all=bool(all_ok)))
    print('SERVER_CLI165', 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok: raise SystemExit(1)


if __name__ == '__main__':
    main()
