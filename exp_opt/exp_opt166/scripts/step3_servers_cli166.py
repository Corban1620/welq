"""exp166 unified live server /health/SSE schema + zero-config CLI audit all three families."""
from __future__ import annotations
import os, sys, json, time, subprocess, urllib.request, http.client, socket
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import common166 as C

OUT = C.RES / 'step3_servers_cli166.jsonl'
LOGD = C.WORK / 'server_logs'; LOGD.mkdir(parents=True, exist_ok=True)
REQUIRED = ('family', 'version', 'requested_spec_mode', 'resolved_spec_mode',
            'raw_post_dflash_headroom_gib', 'lookup_enabled', 'dflash_loaded',
            'lookup_stats')


def child_env():
    env = os.environ.copy()
    env.update(PYTORCH_CUDA_ALLOC_CONF='', MALLOC_ARENA_MAX='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH'] = str(ROOT)
    env['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WMAA_BUILD)
    env['WELQ_MUSE_BUILD_DIR'] = str(C.MUSE_BUILD)
    env['WELQ_MUSE_MR_BUILD_DIR'] = str(C.MUSE_MR_BUILD)
    env['WELQ_GEMV_BUILD_DIR'] = str(C.GEMV_BUILD)
    env['WELQ_VITERBI_BUILD_DIR'] = str(C.MUSE_VBUILD)
    env['WELQ_MUSE_ASSISTANT_PATH'] = str(C.MUSE_ASSIST)
    env['WELQ_NEMOTRON_BUILD_DIR'] = str(C.CAS_VBUILD)
    return env


def wait_port(port, proc, logpath, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited {proc.returncode}: ' + Path(logpath).read_text()[-3000:])
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                return json.loads(r.read()), time.time() - t0
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f'server port {port} not ready')


def sse(port, body, timeout=300):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    t0 = time.perf_counter(); status = 0; done = False; nt = 0; text = []
    conn.request('POST', '/v1/chat/completions', json.dumps(body),
                 headers={'Content-Type': 'application/json'})
    resp = conn.getresponse(); status = resp.status
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode('utf-8', 'ignore').strip()
        if not s.startswith('data: '):
            continue
        p = s[6:]
        if p == '[DONE]':
            done = True; break
        o = json.loads(p)
        u = o.get('usage')
        if u:
            nt = int(u.get('completion_tokens', nt))
        for ch in o.get('choices') or []:
            d = ch.get('delta') or {}
            if d.get('content') or d.get('reasoning_content'):
                text.append(d['content'] if d.get('content') else d.get('reasoning_content'))
    wall = time.perf_counter() - t0
    resp.close(); conn.close()
    return dict(status=status, done=done, nt=nt, wall_s=round(wall, 3),
                tok_s=round(nt / max(wall, 1e-9), 2), text=''.join(text)[:120])


def test_server(family, ckpt, extra, port, env):
    logp = LOGD / f'server_{family}.log'
    cmd = [C.PY, '-m', 'welq.cli', 'serve', str(ckpt), '--host', '127.0.0.1',
           '--port', str(port)] + list(extra)
    lf = open(logp, 'w')
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        health, ready_s = wait_port(port, proc, logp)
        missing = [k for k in REQUIRED if k not in health]
        schema_ok = bool(not missing and health.get('version') == '1.0.0' and
                         health.get('family') in (family, 'muse_glimmer_dense'))
        r = sse(port, dict(model='x', messages=[{'role': 'user', 'content': 'Count from 1 to 3.'}],
                           temperature=0.0, max_tokens=4, stream=True))
        rec = dict(kind='server166', family=family, checkpoint=str(ckpt),
                   health=health, missing_fields=missing,
                   schema_ok=schema_ok, ready_s=round(ready_s, 2), sse=r,
                   pass_all=bool(schema_ok and r['status'] == 200 and r['done'] and r['nt'] > 0),
                   log_tail='\n'.join(Path(logp).read_text().strip().splitlines()[-4:]))
        return rec
    finally:
        try:
            proc.terminate(); proc.wait(timeout=30)
        except Exception:
            try: proc.kill()
            except Exception: pass
        try: lf.close()
        except Exception: pass


def run_cli(args, timeout=900):
    t0 = time.time()
    r = subprocess.run([C.PY, '-m', 'welq.cli'] + list(args), cwd=str(ROOT),
                       env=child_env(), capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + '\n' + r.stderr), round(time.time() - t0, 2)


def main():
    if OUT.exists():
        OUT.unlink()
    env = child_env()
    all_ok = True
    # version
    rc, out, wall = run_cli(['--version'])
    ok = rc == 0 and 'welq 1.0.0' in out
    C.append(OUT, dict(kind='cli_version166', rc=rc, ok=ok, output=out.strip()[:200], wall_s=wall))
    all_ok = all_ok and ok
    # info all locked checkpoints (zero-config metadata only)
    tiers = [('nemochonk', t, C.NEMO_CKPT[t]) for t in C.NEMO_TIERS] + \
            [('nemotron_h', t, C.CAS_CKPT[t]) for t in C.CAS_TIERS] + \
            [('muse_glimmer_dense', '2.5', C.MUSE_CKPT)]
    for fam, tier, ck in tiers:
        rc, out, wall = run_cli(['info', str(ck), '--json'])
        try:
            info = json.loads(out)
        except Exception:
            info = {}
        ok = bool(rc == 0 and info.get('model_family') == fam)
        C.append(OUT, dict(kind='cli_info166', family=fam, tier=tier, rc=rc,
                           model_family=info.get('model_family'), ok=ok, wall_s=wall))
        all_ok = all_ok and ok
    # zero-config positional run/bench for each family (small max tokens)
    family_cases = [
        ('nemochonk', '2.50', C.NEMO_CKPT['2.50'],
         ['--offload', 'tiered', '--vram-budget-gb', '14', '--ram-budget-gb', '32',
          '--spec-mode', 'auto', '--max-ctx', '2048', '--max-tokens', '4']),
        ('nemotron_h', '2.0', C.CAS_CKPT['2.0'],
         ['--offload', 'none', '--spec-mode', 'auto', '--max-ctx', '2048', '--max-tokens', '4']),
        ('muse_glimmer_dense', '2.5', C.MUSE_CKPT,
         ['--max-ctx', '2048', '--max-tokens', '4']),
    ]
    for fam, tier, ck, extra in family_cases:
        rc, out, wall = run_cli(['run', str(ck), '--prompt', 'Hello'] + extra)
        low = out.lower()
        ok = bool(rc == 0 and ('family' in low or 'muse_glimmer' in low or 'nemochonk' in low))
        C.append(OUT, dict(kind='cli_run166', family=fam, tier=tier, rc=rc, ok=ok,
                           wall_s=wall, tail='\n'.join(out.strip().splitlines()[-8:])))
        all_ok = all_ok and ok
        rc, out, wall = run_cli(['bench', str(ck), '--prompt', 'Hello'] + extra)
        ok = bool(rc == 0)
        C.append(OUT, dict(kind='cli_bench166', family=fam, tier=tier, rc=rc, ok=ok,
                           wall_s=wall, tail='\n'.join(out.strip().splitlines()[-8:])))
        all_ok = all_ok and ok
    # live servers (one representative tier each, fresh process)
    srv_cases = [
        ('nemochonk', '2.50', C.NEMO_CKPT['2.50'], 18660,
         ['--max-ctx', '2048', '--spec-mode', 'auto', '--offload', 'tiered',
          '--vram-budget-gb', '14', '--ram-budget-gb', '32']),
        ('nemotron_h', '2.0', C.CAS_CKPT['2.0'], 18661,
         ['--max-ctx', '2048', '--spec-mode', 'auto', '--offload', 'none']),
        ('muse_glimmer_dense', '2.5', C.MUSE_CKPT, 18662,
         ['--max-ctx', '2048', '--spec-mode', 'auto']),
    ]
    for fam, tier, ck, port, extra in srv_cases:
        try:
            rec = test_server(fam, ck, extra, port, env)
        except Exception as e:
            rec = dict(kind='server166', family=fam, checkpoint=str(ck), pass_all=False,
                       error=f'{type(e).__name__}: {e}')
        C.append(OUT, rec)
        all_ok = all_ok and bool(rec.get('pass_all'))
        print('[servers_cli166] server', fam, 'PASS' if rec.get('pass_all') else 'FAIL', flush=True)
    C.append(OUT, dict(kind='servers_cli_summary166', pass_all=bool(all_ok)))
    print('SERVERS_CLI166', 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
