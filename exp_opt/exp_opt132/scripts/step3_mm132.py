"""exp132 Step 3: runtime source audit + editable install/help + `welq run --image`
+ live loopback `welq serve` OpenAI image_url SSE/non-stream (v127+Vision+MTP+INT4)."""
from __future__ import annotations
import os, sys, json, time, re, base64, subprocess, argparse, resource, signal
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
from PIL import Image
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt132/results'
WORK = ROOT / 'exp_opt/exp_opt132/work'
IMGS = WORK / 'test_imgs'
OUT = RES / 'step3_mm132.jsonl'
VENV = ROOT / 'exp_opt/exp_opt1/.venv'
PY = str(VENV / 'bin/python')
WELQ_BIN = str(VENV / 'bin/welq')
BUILD = str(ROOT / 'exp_opt/exp_opt132/work/extbuild_qwen4_decode132_final')
PYDEPS = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
V127 = str(ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127')
MTP = str(ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt')
VISION = str(WORK / 'vision_welq.pt')


def append(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def run_env():
    env = os.environ.copy()
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    env['WELQ_Q4_DECODE_BUILD'] = BUILD
    env['WELQ_TOKENIZER_DEPS'] = PYDEPS
    env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
    return env


def qa_check(key, text, meta):
    low = text.lower()
    if key == 'ocr_code':
        return bool('WELQ-9070XT-v132' in text and
                    any(k.lower() in low for k in meta[key]['bug_keywords']))
    if key == 'bar_chart':
        return bool(re.search(r'\bD\s*=\s*64\b', text) or 'D=64' in text)
    return bool('yellow' in low and 'star' in low)


def source_audit():
    import ast
    runtime_py = []
    for sub in ('engine', 'models', 'eval', 'codebooks', 'kernels'):
        runtime_py += sorted((ROOT / 'welq' / sub).glob('*.py'))
    runtime_py += [ROOT / 'welq/cli.py', ROOT / 'welq/server.py', ROOT / 'welq/__init__.py']
    bad_exp, bad_sys, bad_imports = [], [], []
    for p in runtime_py:
        txt = p.read_text()
        if 'exp_opt' in txt:
            bad_exp.append(str(p.relative_to(ROOT)))
        if p.parent.name == 'engine' or p.name == 'server.py':
            if 'sys.path' in txt:
                bad_sys.append(str(p.relative_to(ROOT)))
        tree = ast.parse(txt)
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                mods = [n.module]
            for m in mods:
                if 'exp_opt' in m:
                    bad_imports.append(f'{p.relative_to(ROOT)}:{m}')
    env = os.environ.copy()
    for k in ('WELQ_TOKENIZER_DEPS', 'WELQ_Q4_DECODE_BUILD'):
        env.pop(k, None)
    env['PYTHONPATH'] = str(ROOT)
    code = ("import sys,json; pre=set(sys.path); "
            "import welq.engine.qwen4_engine, welq.engine.qwen4_vision, welq.engine.qwen4_mtp, "
            "welq.engine.qwen4_spec, welq.engine.native_sampling, welq.server, welq.cli; "
            "bad=[m for m in sys.modules if 'exp_opt' in m]; "
            "added=[p for p in sys.path if p not in pre]; "
            "badp=[p for p in added if 'exp_opt' in p and '/.venv/' not in p]; "
            "print(json.dumps({'bad_modules':bad,'bad_paths':badp,'nmods':len(sys.modules)}))")
    r = subprocess.run([PY, '-c', code], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    imp = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else dict(error=r.stderr[-800:], bad_modules=['<import failed>'], bad_paths=[])
    rec = dict(kind='step3_source_audit132', n_runtime_files=len(runtime_py),
               runtime_exp_opt_files=bad_exp, runtime_sys_path_files=bad_sys,
               runtime_exp_opt_imports=bad_imports, import_audit=imp,
               pass_all=bool(not bad_exp and not bad_sys and not bad_imports and
                             not imp.get('bad_modules') and not imp.get('bad_paths')))
    append(rec); return rec


def install_and_help():
    r = subprocess.run([PY, '-m', 'pip', 'install', '-e', '.', '--no-build-isolation', '--no-deps'],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    rec = dict(kind='step3_install132', returncode=r.returncode,
               console_script_exists=Path(WELQ_BIN).exists(),
               pass_all=bool(r.returncode == 0 and Path(WELQ_BIN).exists()))
    append(rec)
    r = subprocess.run([WELQ_BIN, '--help'], capture_output=True, text=True, timeout=120)
    txt = r.stdout + r.stderr
    has_all = all(k in txt for k in ('run', 'bench', 'chat', 'serve'))
    rr = subprocess.run([WELQ_BIN, 'run', '--help'], capture_output=True, text=True, timeout=120)
    has_vision = all(k in rr.stdout for k in ('--image', '--vision', '--vision-path'))
    rec2 = dict(kind='step3_help132', returncode=r.returncode,
                help_has_all_subcommands=has_all, run_has_vision_flags=has_vision,
                pass_all=bool(r.returncode == 0 and has_all and has_vision and rr.returncode == 0))
    append(rec2); return rec, rec2


def cli_image_run(meta):
    m = meta['ocr_code']
    cmd = [WELQ_BIN, 'run', '--checkpoint', V127, '--kv-dtype', 'int4', '--max-ctx', '8192',
           '--mtp', '--mtp-path', MTP, '--draft-k', '2', '--vision-path', VISION,
           '--image', str(IMGS / m['file']), '--prompt', m['prompt'], '--max-tokens', '64']
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(ROOT), env=run_env(), capture_output=True, text=True, timeout=900)
    txt = r.stdout + '\n' + r.stderr
    resp = ''
    mm = re.search(r'^response: (.*?)^prefill:', r.stdout, re.M | re.S)
    if mm:
        resp = mm.group(1).strip()
    dec = re.search(r'^decode: ([0-9.]+) tok/s', r.stdout, re.M)
    qa = qa_check('ocr_code', resp, meta)
    rec = dict(kind='step3_cli_mm132', returncode=r.returncode, elapsed_s=round(time.time() - t0, 2),
               response=resp[:300], decode_tok_s=float(dec.group(1)) if dec else None,
               qa_pass=qa, output_tail=txt[-1000:],
               pass_all=bool(r.returncode == 0 and qa))
    append(rec); return rec


def server_loopback(meta, port=18932):
    import urllib.request, http.client as http_client
    def health():
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode())
    def sse(body, timeout=300):
        conn = http_client.HTTPConnection('127.0.0.1', port, timeout=timeout)
        conn.request('POST', '/v1/chat/completions', body=json.dumps(body),
                     headers={'Content-Type': 'application/json'})
        resp = conn.getresponse(); st = resp.status
        t0 = time.perf_counter(); first = None; chunks = []; usage = None; finish = None
        content = []; reasoning = []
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
            obj = json.loads(payload)
            if obj.get('usage'):
                usage = obj['usage']
            for ch in obj.get('choices') or []:
                delta = ch.get('delta') or {}
                c = delta.get('content'); r = delta.get('reasoning_content')
                if c or r:
                    if first is None:
                        first = (time.perf_counter() - t0) * 1000.0
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
        total_s = time.perf_counter() - t0
        resp.close(); conn.close()
        return dict(status=st, done=bool(chunks and chunks[-1] == '[DONE]'),
                    content=''.join(content), reasoning=''.join(reasoning),
                    ttft_ms=round(first, 2) if first is not None else None,
                    total_s=round(total_s, 4), chunks=len(chunks), usage=usage, finish=finish)
    def nonstream(body, timeout=300):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'}, method='POST')
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode())
        total_s = time.perf_counter() - t0
        msg = obj['choices'][0]['message']
        return dict(status=200, content=msg.get('content', ''), reasoning=msg.get('reasoning_content', ''),
                    ttft_ms=None, total_s=round(total_s, 4), usage=obj.get('usage'),
                    finish=obj['choices'][0].get('finish_reason'))
    log = WORK / 'step3_server132.log'
    cmd = [WELQ_BIN, 'serve', '--checkpoint', V127, '--port', str(port), '--max-ctx', '8192',
           '--kv-dtype', 'int4', '--mtp', '--mtp-path', MTP, '--draft-k', '2',
           '--vision', '--vision-path', VISION, '--enable-thinking', '--prefix-cache']
    t0 = time.time()
    with open(log, 'w') as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=run_env(), stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False; h = None; ready_s = None
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError('server exited rc=%s\n%s' % (proc.returncode, log.read_text()[-3000:]))
            try:
                st, h = health()
                if st == 200:
                    ready = True; ready_s = time.time() - t0; break
            except Exception:
                pass
            time.sleep(0.5)
        assert ready, 'health timeout\n' + log.read_text()[-3000:]
        h_ok = all(k in h for k in ('checkpoint', 'kv_dtype', 'max_ctx', 'mtp_enabled', 'vision_enabled',
                                    'prefix_cache_hits', 'vram_gib'))
        rec_h = dict(kind='step3_server_health132', ready_s=round(ready_s, 3), health=h,
                     health_keys_ok=bool(h_ok), vision_enabled=bool(h.get('vision_enabled')),
                     vision_loaded=bool(h.get('vision_loaded')),
                     kv_dtype_int4=bool(h.get('kv_dtype') == 'int4'),
                     mtp_enabled=bool(h.get('mtp_enabled')),
                     pass_all=bool(h_ok and h.get('vision_enabled') and h.get('vision_loaded') and
                                   h.get('kv_dtype') == 'int4' and h.get('mtp_enabled')))
        append(rec_h)
        rows = []
        for key in ('ocr_code', 'bar_chart'):
            m = meta[key]
            im = Image.open(IMGS / m['file']).convert('RGB')
            import io
            buf = io.BytesIO(); im.save(buf, format='PNG')
            uri = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
            body = dict(model='qwen4-35b-welq',
                        messages=[{'role': 'user', 'content': [
                            {'type': 'text', 'text': m['prompt']},
                            {'type': 'image_url', 'image_url': {'url': uri}}]}],
                        reasoning_effort='off', temperature=0.0, max_tokens=64)
            for stream in (True, False):
                b = dict(body); b['stream'] = stream
                res = sse(b) if stream else nonstream(b)
                content = res['content']
                qa = qa_check(key, content, meta)
                ct = int((res.get('usage') or {}).get('completion_tokens', 0) or 0)
                if stream:
                    ttft = res['ttft_ms'] or 0.0
                    dec_tok_s = max(0, ct - 1) / max(1e-9, res['total_s'] - ttft / 1000.0)
                else:
                    dec_tok_s = ct / max(1e-9, res['total_s'])
                rec = dict(kind='step3_server_mm132', image=key, stream=stream,
                           status=res['status'], done=res.get('done'), chunks=res.get('chunks'),
                           ttft_ms=res.get('ttft_ms'), total_s=res['total_s'],
                           completion_tokens=ct, decode_tok_s=round(dec_tok_s, 2),
                           content=content[:300], finish=res.get('finish'),
                           qa_pass=qa, pass_all=bool(res['status'] == 200 and qa and
                                                     (res.get('done') if stream else True)))
                rows.append(rec); append(rec)
                print(f'[step3-132] {key} stream={stream} ttft={res.get("ttft_ms")} '
                      f'tok_s={dec_tok_s:.1f} qa={qa} content={content[:80]!r}', flush=True)
        st, h2 = health()
        rec_sum = dict(kind='step3_server_summary132', n_cases=len(rows),
                       n_pass=int(sum(1 for r in rows if r['pass_all'])),
                       stream_ttft_ms_min=min(r['ttft_ms'] for r in rows if r['stream']),
                       stream_ttft_ms_max=max(r['ttft_ms'] for r in rows if r['stream']),
                       stream_tok_s_min=min(r['decode_tok_s'] for r in rows if r['stream']),
                       vram_gib=h2.get('vram_gib'), vram_reserved_gib=h2.get('vram_reserved_gib'),
                       budget_gib=15.2,
                       pass_all=bool(all(r['pass_all'] for r in rows) and rec_h['pass_all'] and
                                     h2.get('vram_gib', 99) <= 15.2 and h2.get('vram_reserved_gib', 99) <= 15.2))
        append(rec_sum)
        return rec_h, rows, rec_sum
    finally:
        try:
            proc.send_signal(signal.SIGTERM); proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill(); proc.wait(timeout=10)
            except Exception:
                pass


def main():
    global OUT
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--mode', default='audit,install,cli,server')
    ap.add_argument('--port', type=int, default=18932)
    args = ap.parse_args()
    OUT = Path(args.out); OUT.parent.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(IMGS / 'meta.json'))
    modes = args.mode.split(',')
    if 'audit' in modes:
        source_audit()
    if 'install' in modes:
        install_and_help()
    if 'cli' in modes:
        cli_image_run(meta)
    if 'server' in modes:
        server_loopback(meta, args.port)


if __name__ == '__main__':
    main()
