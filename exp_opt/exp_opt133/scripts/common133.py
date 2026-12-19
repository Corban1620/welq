"""Shared paths/helpers for exp_opt133 (Phase 8B)."""
from __future__ import annotations
import os, sys, json, time, signal, subprocess, urllib.request, http.client, base64, io
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt133/results'
WORK = ROOT / 'exp_opt/exp_opt133/work'
SCRIPTS = ROOT / 'exp_opt/exp_opt133/scripts'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
IMGS = ROOT / 'exp_opt/exp_opt132/work/test_imgs'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
WELQ = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/welq')
BUILD = str(ROOT / 'exp_opt/exp_opt132/work/extbuild_qwen4_decode132_final')
PYDEPS = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
RES.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def run_env():
    env = os.environ.copy()
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    env['WELQ_Q4_DECODE_BUILD'] = BUILD
    env['WELQ_TOKENIZER_DEPS'] = PYDEPS
    env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
    return env


def qa_check(key, text, meta):
    import re
    low = text.lower()
    if key == 'ocr_code':
        return bool('WELQ-9070XT-v132' in text and
                    any(k.lower() in low for k in meta[key]['bug_keywords']))
    if key == 'bar_chart':
        return bool(re.search(r'\bD\s*=\s*64\b', text) or 'D=64' in text)
    return bool('yellow' in low and 'star' in low)


class ServerHandle:
    def __init__(self, port, args_extra=None, log_name='server133.log', ckpt=None):
        self.port = int(port)
        ck = str(ckpt or V127)
        cmd = [PY, '-m', 'welq.server', '--checkpoint', ck, '--port', str(self.port),
               '--max-ctx', '8192', '--kv-dtype', 'int4', '--mtp', '--mtp-path', str(MTP),
               '--draft-k', '2', '--prefix-cache', '--cache-slots', '2']
        if args_extra:
            cmd += list(args_extra)
        self.log = WORK / log_name
        self.lf = open(self.log, 'w')
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=run_env(),
                                     stdout=self.lf, stderr=subprocess.STDOUT)
        self.ready_s = None
        t0 = time.time()
        h = None
        for _ in range(700):
            if self.proc.poll() is not None:
                raise RuntimeError('server exited rc=%s\n%s' % (self.proc.returncode, self.log.read_text()[-3000:]))
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=2) as r:
                    h = json.loads(r.read())
                self.ready_s = time.time() - t0
                self.health0 = h
                break
            except Exception:
                time.sleep(0.25)
        if h is None:
            raise RuntimeError('health timeout\n' + self.log.read_text()[-3000:])

    def health(self):
        with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=5) as r:
            return json.loads(r.read())

    def post_nonstream(self, body, timeout=300, headers=None):
        hdrs = {'Content-Type': 'application/json'}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}/v1/chat/completions',
                                     data=json.dumps(body).encode(), headers=hdrs, method='POST')
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            obj = json.loads(r.read().decode())
        return dict(status=200, total_s=time.perf_counter() - t0, obj=obj,
                    content=obj['choices'][0]['message'].get('content', ''),
                    welq=obj.get('welq') or {}, usage=obj.get('usage') or {})

    def post_sse(self, body, timeout=300, max_chunks=None, close_after=None, close_socket=True):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        conn.request('POST', '/v1/chat/completions', json.dumps(body),
                     headers={'Content-Type': 'application/json'})
        resp = conn.getresponse()
        st = resp.status
        t0 = time.perf_counter(); first = None; chunks = []; usage = None; finish = None
        content = []; reasoning = []; raw_lines = []
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.decode('utf-8').strip()
                if not s.startswith('data: '):
                    continue
                payload = s[6:]
                chunks.append(payload); raw_lines.append(s)
                if payload == '[DONE]':
                    break
                obj = json.loads(payload)
                if obj.get('usage'):
                    usage = obj['usage']; usage_welq = obj.get('welq')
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
                if close_after is not None and len(chunks) >= close_after:
                    # client intentionally closes the socket mid-stream
                    if close_socket:
                        try:
                            import socket as _sock
                            conn.sock.shutdown(_sock.SHUT_RDWR)
                        except Exception:
                            pass
                        conn.close()
                    return dict(status=st, closed=True, chunks=len(chunks),
                                content=''.join(content), reasoning=''.join(reasoning),
                                ttft_ms=round(first, 3) if first is not None else None,
                                total_s=time.perf_counter() - t0, raw_lines=raw_lines)
        except Exception as e:
            return dict(status=st, closed=True, chunks=len(chunks),
                        content=''.join(content), reasoning=''.join(reasoning),
                        ttft_ms=round(first, 3) if first is not None else None,
                        total_s=time.perf_counter() - t0, error=str(e), raw_lines=raw_lines)
        finally:
            try:
                resp.close(); conn.close()
            except Exception:
                pass
        total_s = time.perf_counter() - t0
        obj = None
        return dict(status=st, closed=False, done=bool(chunks and chunks[-1] == '[DONE]'),
                    content=''.join(content), reasoning=''.join(reasoning),
                    ttft_ms=round(first, 3) if first is not None else None,
                    total_s=total_s, chunks=len(chunks), usage=usage, finish=finish,
                    raw_lines=raw_lines)

    def stop(self):
        try:
            self.proc.send_signal(signal.SIGTERM)
            self.proc.wait(timeout=20)
        except Exception:
            try:
                self.proc.kill(); self.proc.wait(timeout=10)
            except Exception:
                pass
        try:
            self.lf.close()
        except Exception:
            pass

    def close(self):
        self.stop()


def image_data_uri(path):
    from PIL import Image
    im = Image.open(path).convert('RGB')
    buf = io.BytesIO(); im.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
