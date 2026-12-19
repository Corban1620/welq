"""exp131 Step 3: packaging + unified CLI + server smoke.

Checks: zero exp_opt imports/sys.path in runtime modules; editable pip install;
`welq --help`; `welq run --kv-dtype int4 --mtp`; `welq serve` /health + SSE smoke.
"""
from __future__ import annotations
import os, sys, json, time, re, subprocess, argparse, resource, signal, importlib
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt131/results'
OUT = RES / 'step3_packaging131.jsonl'
VENV = ROOT / 'exp_opt/exp_opt1/.venv'
PY = str(VENV / 'bin/python')
WELQ_BIN = str(VENV / 'bin/welq')
BUILD = str(ROOT / 'exp_opt/exp_opt131/work/extbuild_qwen4_decode131')
PYDEPS = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
V128 = str(ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128')
MTP = str(ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt')
SMOKE_INPUTS = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'


def append(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def run_env(extra=None):
    env = os.environ.copy()
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    env['WELQ_Q4_DECODE_BUILD'] = BUILD
    env['WELQ_TOKENIZER_DEPS'] = PYDEPS
    if extra:
        env.update(extra)
    return env


def source_audit():
    runtime_py = []
    for sub in ('engine', 'models', 'eval', 'codebooks', 'kernels'):
        runtime_py += sorted((ROOT / 'welq' / sub).glob('*.py'))
    runtime_py += [ROOT / 'welq/cli.py', ROOT / 'welq/server.py', ROOT / 'welq/__init__.py']
    bad_exp, bad_sys = [], []
    for p in runtime_py:
        txt = p.read_text()
        if 'exp_opt' in txt:
            bad_exp.append(str(p.relative_to(ROOT)))
        # engine/server must not mutate sys.path; cli only optional tokenizer deps env
        if p.parent.name == 'engine' or p.name == 'server.py':
            if 'sys.path' in txt:
                bad_sys.append(str(p.relative_to(ROOT)))
    # AST import audit: no imports from exp_opt_* modules anywhere in runtime tree
    import ast
    bad_imports = []
    for p in runtime_py:
        tree = ast.parse(p.read_text())
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                mods = [n.module]
            for m in mods:
                if m.startswith('exp_opt') or 'exp_opt' in m:
                    bad_imports.append(f'{p.relative_to(ROOT)}:{m}')
    # fresh-import audit in subprocess with clean path (no exp_opt pydeps)
    env = os.environ.copy()
    env.pop('WELQ_TOKENIZER_DEPS', None)
    env.pop('WELQ_Q4_DECODE_BUILD', None)
    env['PYTHONPATH'] = str(ROOT)
    code = ("import sys; pre=set(sys.path); "
            "import welq.engine.qwen4_engine, welq.engine.qwen4_mtp, "
            "welq.engine.qwen4_spec, welq.engine.native_sampling, welq.server, welq.cli; "
            "bad=[m for m in sys.modules if 'exp_opt' in m]; "
            "added=[p for p in sys.path if p not in pre]; "
            "badp=[p for p in added if 'exp_opt' in p and '/.venv/' not in p]; "
            "import json; print(json.dumps({'bad_modules':bad,'bad_paths':badp,"
            "'added_paths':added,'nmods':len(sys.modules)}))")
    r = subprocess.run([PY, '-c', code], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    imp = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else dict(error=r.stderr[-1000:], bad_modules=['<import failed>'], bad_paths=[])
    rec = dict(kind='step3_source_audit131', n_runtime_files=len(runtime_py),
               runtime_exp_opt_files=bad_exp, runtime_sys_path_files=bad_sys,
               runtime_exp_opt_imports=bad_imports, import_audit=imp,
               cli_tokenizer_env_fallback=('WELQ_TOKENIZER_DEPS' in (ROOT / 'welq/cli.py').read_text()),
               pass_all=bool(not bad_exp and not bad_sys and not bad_imports and
                             not imp.get('bad_modules') and not imp.get('bad_paths')))
    append(rec)
    return rec


def pip_install():
    r = subprocess.run([PY, '-m', 'pip', 'install', '-e', '.', '--no-build-isolation', '--no-deps'],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    txt = (r.stdout + '\n' + r.stderr)
    rec = dict(kind='step3_install131', returncode=r.returncode,
               console_script_exists=Path(WELQ_BIN).exists(),
               output_tail=txt[-1200:], pass_all=bool(r.returncode == 0 and Path(WELQ_BIN).exists()))
    append(rec)
    assert rec['pass_all'], txt[-2000:]
    return rec


def cli_help():
    r = subprocess.run([WELQ_BIN, '--help'], capture_output=True, text=True, timeout=120)
    txt = r.stdout + r.stderr
    has_all = all(k in txt for k in ('run', 'bench', 'chat', 'serve'))
    # also check subcommand helps quickly
    subs = {}
    for sc in ('run', 'bench', 'chat', 'serve'):
        rr = subprocess.run([WELQ_BIN, sc, '--help'], capture_output=True, text=True, timeout=120)
        subs[sc] = bool(rr.returncode == 0 and '--checkpoint' in (rr.stdout + rr.stderr))
    rec = dict(kind='step3_help131', returncode=r.returncode, help_has_all_subcommands=has_all,
               subcommand_help=subs, help_excerpt=txt[:1200],
               pass_all=bool(r.returncode == 0 and has_all and all(subs.values())))
    append(rec)
    return rec


def cli_run():
    prompt = 'Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:'
    cmd = [WELQ_BIN, 'run', '--checkpoint', V128, '--kv-dtype', 'int4', '--max-ctx', '8192',
           '--mtp', '--mtp-path', MTP, '--draft-k', '2', '--prompt', prompt,
           '--max-tokens', '16']
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(ROOT), env=run_env(), capture_output=True, text=True, timeout=900)
    txt = r.stdout + '\n' + r.stderr
    resp = ''
    m = re.search(r'^response: (.*)$', r.stdout, re.M)
    if m:
        resp = m.group(1)
    dec = re.search(r'^decode: ([0-9.]+) tok/s', r.stdout, re.M)
    kv_ok = 'kv_dtype: int4' in r.stdout
    rec = dict(kind='step3_cli_run131', returncode=r.returncode, elapsed_s=round(time.time() - t0, 2),
               response=resp[:300], decode_tok_s=float(dec.group(1)) if dec else None,
               kv_dtype_int4=bool(kv_ok), output_tail=txt[-1500:],
               pass_all=bool(r.returncode == 0 and len(resp.strip()) > 0 and kv_ok))
    append(rec)
    return rec


def server_smoke(port=18931):
    import urllib.request, urllib.error, http.client as http_client
    def http(path, body=None, headers=None, timeout=180):
        url = f'http://127.0.0.1:{port}{path}'
        data = None if body is None else json.dumps(body).encode('utf-8')
        h = {'Content-Type': 'application/json'} if body is not None else {}
        if headers:
            h.update(headers)
        req = urllib.request.Request(url, data=data, headers=h, method='POST' if body is not None else 'GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode('utf-8')
    def sse_req(body, timeout=180):
        conn = http_client.HTTPConnection('127.0.0.1', port, timeout=timeout)
        conn.request('POST', '/v1/chat/completions', body=json.dumps(body),
                     headers={'Content-Type': 'application/json'})
        resp = conn.getresponse()
        st = resp.status
        chunks = []
        while True:
            line = resp.readline()
            if not line:
                break
            s = line.decode('utf-8').strip()
            if not s.startswith('data: '):
                continue
            payload = s[6:]
            chunks.append(payload)
            if payload == '[DONE]':
                break
        resp.close(); conn.close()
        return st, chunks
    logdir = ROOT / 'exp_opt/exp_opt131/work'; logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / 'step3_server131.log'
    cmd = [WELQ_BIN, 'serve', '--checkpoint', V128, '--port', str(port), '--max-ctx', '8192',
           '--kv-dtype', 'int4', '--mtp', '--mtp-path', MTP, '--draft-k', '2',
           '--enable-thinking', '--prefix-cache']
    t0 = time.time()
    with open(log, 'w') as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=run_env(), stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False; health = None; ready_s = None
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError('server exited rc=%s\n%s' % (proc.returncode, log.read_text()[-3000:]))
            try:
                st, h = http('/health', timeout=5)
                if st == 200:
                    ready = True; health = json.loads(h); ready_s = time.time() - t0; break
            except Exception:
                pass
            time.sleep(0.5)
        assert ready, 'health timeout'
        body = dict(model='qwen4-35b-welq',
                    messages=[{'role': 'user', 'content': 'Say hi.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=8, stream=True)
        st, chunks = sse_req(body, timeout=300)
        done = bool(chunks and chunks[-1] == '[DONE]')
        content_parts = []
        finish = None
        for c in chunks:
            if c == '[DONE]':
                continue
            obj = json.loads(c)
            for ch in obj.get('choices', []):
                d = ch.get('delta') or {}
                if d.get('content'):
                    content_parts.append(d['content'])
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
        content = ''.join(content_parts)
        health_ok = all(k in health for k in ('checkpoint', 'kv_dtype', 'max_ctx', 'mtp_enabled',
                                              'prefix_cache_hits', 'vram_gib'))
        rec = dict(kind='step3_server131', ready_s=round(ready_s, 3), health=health,
                   health_keys_ok=bool(health_ok), kv_dtype_int4=bool(health.get('kv_dtype') == 'int4'),
                   mtp_enabled=bool(health.get('mtp_enabled')),
                   sse_status=st, sse_done=done, sse_content=content, sse_finish=finish,
                   n_sse_data=len(chunks),
                   pass_all=bool(health_ok and health.get('kv_dtype') == 'int4' and
                                 health.get('mtp_enabled') and st == 200 and done and len(content) > 0))
        append(rec)
        return rec
    finally:
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill(); proc.wait(timeout=10)
            except Exception:
                pass


def main():
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--mode', default='audit,install,help,run,server')
    ap.add_argument('--port', type=int, default=18931)
    args = ap.parse_args()
    OUT = Path(args.out); OUT.parent.mkdir(parents=True, exist_ok=True)
    modes = args.mode.split(',')
    if 'audit' in modes:
        source_audit()
    if 'install' in modes:
        pip_install()
    if 'help' in modes:
        cli_help()
    if 'run' in modes:
        cli_run()
    if 'server' in modes:
        server_smoke(args.port)


if __name__ == '__main__':
    main()
