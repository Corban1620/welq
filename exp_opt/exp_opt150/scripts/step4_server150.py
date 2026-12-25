"""exp150 Step 4: live `welq serve --dflash2` SSE loopback check on all 3 tiers."""
from __future__ import annotations
import os, sys, json, time, subprocess, http.client, urllib.request, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C

SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}
OUT = C.RES / 'step4_server150.jsonl'
LOGF = C.WORK / 'server150_live.log'
PORT = 18991


class Srv:
    def __init__(self, ckpt, port):
        env = os.environ.copy()
        env.update(PYTORCH_CUDA_ALLOC_CONF='', WELQ_MUSE_BUILD_DIR=str(C.MUSE_BUILD),
                   WELQ_MUSE_WMMA_BUILD_DIR=str(C.WH),
                   WELQ_GEMV_BUILD_DIR=str(C.GEMV_BUILD),
                   WELQ_VITERBI_BUILD_DIR=str(C.VBUILD),
                   WELQ_MUSE_MR_BUILD_DIR=str(C.MR_BUILD),
                   WELQ_MUSE_ASSISTANT_PATH=str(C.ASSIST),
                   PYTHONPATH=str(ROOT) + os.pathsep + str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        cmd = [C.PY, '-m', 'welq.server', '--checkpoint', str(ckpt), '--port', str(port),
               '--max-ctx', '2048', '--kv-dtype', 'bf16', '--dflash2',
               '--dflash2-path', str(C.ASSIST), '--dspark-thresh', '0.3']
        self.lf = open(LOGF, 'a')
        self.lf.write(f'\n=== start {ckpt} port {port} ===\n'); self.lf.flush()
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=self.lf, stderr=subprocess.STDOUT)
        self.health = None; t0 = time.time()
        for _ in range(4800):
            if self.proc.poll() is not None:
                raise RuntimeError('server exited: ' + LOGF.read_text()[-4000:])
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


def sse_request(port, body, timeout=600):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    t0 = time.perf_counter(); content = []; nt = 0; done = False; status = 0; usage = None; first = None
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
    wall = time.perf_counter() - t0
    resp.close(); conn.close()
    return dict(status=status, done=done, nt=nt, wall_s=round(wall, 3),
                ttft_ms=round(first, 3) if first is not None else None,
                tok_s=round(nt / wall, 2) if wall > 0 else 0.0, usage=usage,
                text=''.join(content)[:160])


def run_tier(tier, port, out):
    tag, ckpt = SPECS[tier]
    srv = Srv(ckpt, port)
    try:
        warm_body = dict(model='muse-glimmer-30b-welq', messages=[{'role': 'user', 'content': 'Say hi.'}],
                         reasoning_effort='low', temperature=0.0, max_tokens=2, stream=True)
        warm = sse_request(port, warm_body)
        warm2 = sse_request(port, dict(warm_body, max_tokens=16))
        body = dict(model='muse-glimmer-30b-welq',
                    messages=[{'role': 'user', 'content': 'Count from 1 to 12, then explain in one sentence why the sky is blue.'}],
                    reasoning_effort='low', temperature=0.0, max_tokens=48, stream=True)
        r = sse_request(port, body)
        h = srv.health
        ok_health = bool(h.get('model_family') == 'muse_glimmer_dense' and h.get('spec_mode') == 'dflash2'
                         and h.get('dflash2') is True)
        ok = bool(r['status'] == 200 and r['done'] and r['nt'] > 0 and len(r['text'].strip()) > 0 and ok_health)
        rec = dict(kind='server150', tier=tier, ckpt=str(ckpt), port=port,
                   ready_s=round(srv.ready_s, 2), health=h,
                   flags=dict(dflash2=True, dspark_thresh=0.3),
                   warm_request=warm, warm_request2=warm2, request=r,
                   warmed_ttft_ms=r['ttft_ms'], pass_health=ok_health,
                   pass_sse=bool(ok), pass_all=bool(ok))
        C.append(out, rec)
        print(f'[server150:{tier}] ready {srv.ready_s:.1f}s warm_ttft {warm["ttft_ms"]} '
              f'measured_ttft {r["ttft_ms"]} tok/s {r["tok_s"]} pass {rec["pass_all"]}', flush=True)
        if not ok: raise SystemExit(1)
    finally:
        srv.stop()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=['2.0', '2.25', '3.0', 'all'], default='all')
    args = ap.parse_args()
    if args.tier == 'all' and OUT.exists(): OUT.unlink()
    tiers = ['2.0', '2.25', '3.0'] if args.tier == 'all' else [args.tier]
    for i, t in enumerate(tiers):
        run_tier(t, PORT + i, OUT)
        gc.collect()


if __name__ == '__main__':
    main()
