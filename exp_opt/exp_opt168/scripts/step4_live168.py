"""exp168 live loopback serving gates: health, multi-turn, Verification, tools, grammar, multimodal."""
from __future__ import annotations
import os, sys, json, time, base64, io, socket, subprocess, urllib.request, urllib.error, argparse, threading
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def post_json(port, body, stream=False, timeout=300):
    data = json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=data,
                                 headers={'Content-Type': 'application/json'})
    if not stream:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())
    t0 = time.time(); first = None; chunks = []; raw_lines = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        status = getattr(r, 'status', 200)
        while True:
            line = r.readline()
            if not line:
                break
            s = line.decode('utf-8', 'replace').strip()
            raw_lines.append(s)
            if not s.startswith('data:'):
                continue
            payload = s[5:].strip()
            if payload == '[DONE]':
                chunks.append({'__done__': True}); break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if first is None:
                first = time.time()
            chunks.append(obj)
    return status, dict(chunks=chunks, raw_lines=raw_lines, wall_s=time.time() - t0,
                        ttft_s=(first - t0) if first else (time.time() - t0))


def sse_reconstruct(res):
    content = []; reasoning = []; calls = {}; finish_reason = None
    for ch in res['chunks']:
        if ch.get('__done__'):
            continue
        for choice in ch.get('choices') or []:
            delta = choice.get('delta') or {}
            if isinstance(delta.get('content'), str):
                content.append(delta['content'])
            if isinstance(delta.get('reasoning_content'), str):
                reasoning.append(delta['reasoning_content'])
            for tc in delta.get('tool_calls') or []:
                idx = int(tc.get('index', 0))
                cur = calls.setdefault(idx, {'id': '', 'type': 'function',
                                             'function': {'name': '', 'arguments': ''}})
                if tc.get('id'): cur['id'] = tc['id']
                if tc.get('type'): cur['type'] = tc['type']
                fn = tc.get('function') or {}
                if fn.get('name'): cur['function']['name'] += fn['name']
                if fn.get('arguments'): cur['function']['arguments'] += fn['arguments']
            if choice.get('finish_reason') is not None:
                finish_reason = choice['finish_reason']
    return dict(content=''.join(content), reasoning_content=''.join(reasoning),
                tool_calls=[calls[k] for k in sorted(calls)], finish_reason=finish_reason,
                usage=[ch.get('usage') for ch in res['chunks'] if ch.get('usage')],
                has_done=any(ch.get('__done__') for ch in res['chunks']),
                n_chunks=len(res['chunks']))


class VramPoller:
    def __init__(self):
        self.max_used = 0; self._stop = False; self._thr = None
    def _run(self):
        while not self._stop:
            try:
                out = subprocess.run(['rocm-smi', '--showmeminfo', 'vram'], capture_output=True,
                                     text=True, timeout=3).stdout
                for ln in out.splitlines():
                    if 'VRAM Total Used Memory (B):' in ln:
                        val = int(ln.split(':')[-1].strip())
                        if val > self.max_used: self.max_used = val
            except Exception:
                pass
            time.sleep(0.15)
    def start(self):
        self._thr = threading.Thread(target=self._run, daemon=True); self._thr.start()
    def stop(self):
        self._stop = True
        if self._thr: self._thr.join(timeout=2)
        return self.max_used / 2**30


def start_server(ckpt, tier):
    port = free_port(); log = C.WORK / f'live168_{tier}.log'
    cmd = [C.PY, '-m', 'welq.cli', 'serve', str(ckpt), '--host', '127.0.0.1',
           '--port', str(port), '--max-ctx', '2048', '--default-max-tokens', '96',
           '--vision']
    env = os.environ.copy(); env['PYTHONPATH'] = str(ROOT); env['MALLOC_ARENA_MAX'] = '1'
    lf = open(log, 'w')
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    h = None
    for _ in range(240):
        if proc.poll() is not None:
            lf.close(); raise RuntimeError('server exited: ' + Path(log).read_text()[-2000:])
        try:
            h = get_json(f'http://127.0.0.1:{port}/health', timeout=5); break
        except Exception:
            time.sleep(0.5)
    if h is None:
        proc.kill(); lf.close(); raise RuntimeError('server not ready: ' + Path(log).read_text()[-2000:])
    return proc, lf, port, h, log


def stop_server(proc, lf):
    try: proc.terminate(); proc.wait(timeout=20)
    except Exception:
        try: proc.kill()
        except Exception: pass
    try: lf.close()
    except Exception: pass


def main():
    from PIL import Image
    from welq.chat.sage_a15 import spawn_subagent_tool_schema
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    args = ap.parse_args()
    out = C.RES / f'step4_live168_{args.tier}.jsonl'
    out.unlink(missing_ok=True)
    ckpt = C.CKPT[args.tier]
    proc = lf = None; poll = VramPoller(); all_ok = True
    try:
        proc, lf, port, health, log = start_server(ckpt, args.tier)
        poll.start()
        want_keys = {'family', 'version', 'requested_spec_mode', 'resolved_spec_mode',
                     'raw_post_dflash_headroom_gib', 'lookup_enabled', 'dflash_loaded', 'lookup_stats'}
        ok_h = bool(set(health.keys()) == want_keys and health['family'] == 'sage_a15' and
                    health['requested_spec_mode'] == 'auto' and health['lookup_enabled'] is True and
                    health['dflash_loaded'] is False)
        C.append(out, dict(kind='live168', tier=args.tier, test='health', health=health,
                           pass_=ok_h)); all_ok = all_ok and ok_h
        models = get_json(f'http://127.0.0.1:{port}/v1/models')
        ids = [x.get('id') for x in (models.get('data') or [])]
        ok_m = bool(models.get('object') == 'list' and ckpt.name in ids)
        C.append(out, dict(kind='live168', tier=args.tier, test='models', ids=ids, pass_=ok_m))
        all_ok = all_ok and ok_m
        # multi-turn SSE
        msgs = [{'role': 'user', 'content': 'My name is Corban. Remember it.'},
                {'role': 'assistant', 'content': 'I will remember.'},
                {'role': 'user', 'content': 'What is my name? Answer in one short sentence.'}]
        code, res_mt = post_json(port, {'messages': msgs, 'stream': True, 'temperature': 0.0,
                                        'max_tokens': 128}, stream=True)
        rec = sse_reconstruct(res_mt)
        ok_mt = bool(code == 200 and rec['has_done'] and rec['finish_reason'] == 'stop' and
                     len(rec['content'].strip()) > 0 and 'thinking' not in rec['content'])
        C.append(out, dict(kind='live168', tier=args.tier, test='multi_turn_sse', code=code,
                           reconstructed=rec, pass_=ok_mt)); all_ok = all_ok and ok_mt
        # Verification Mode
        code, res_v = post_json(port, {'messages': [{'role': 'system', 'content': 'You are careful and concise.'},
                                                    {'role': 'user', 'content': 'What is 2+2? Answer briefly.'}],
                                       'chat_template_kwargs': {'verification': True},
                                       'stream': True, 'temperature': 0.0, 'max_tokens': 128}, stream=True)
        recv = sse_reconstruct(res_v)
        bad_code, bad_body = post_json(port, {'messages': [{'role': 'user', 'content': 'hi'}],
                                              'chat_template_kwargs': {'verification': True},
                                              'stream': False, 'max_tokens': 4})
        ok_v = bool(code == 200 and recv['has_done'] and len(recv['content'].strip()) > 0 and
                    bad_code == 400)
        C.append(out, dict(kind='live168', tier=args.tier, test='verification_mode', code=code,
                           reconstructed=recv, bad_code=bad_code, bad_body=bad_body,
                           pass_=ok_v)); all_ok = all_ok and ok_v
        # tool call + follow-up
        tools = [spawn_subagent_tool_schema()]
        tool_prompt = ('Use the spawn_subagent tool to dispatch two independent research tasks in parallel: '
                       '(1) find the capital of France, (2) find the capital of Japan. '
                       'Each task needs task, context, and expected_output fields.')
        code, res_t = post_json(port, {'messages': [{'role': 'user', 'content': tool_prompt}],
                                       'tools': tools, 'stream': True, 'temperature': 0.0,
                                       'max_tokens': 256}, stream=True)
        rect = sse_reconstruct(res_t)
        tool_ok = False; tool_info = {}
        if rect['tool_calls']:
            tc = rect['tool_calls'][0]
            fn = tc['function']['name']
            try:
                args_obj = json.loads(tc['function']['arguments'])
                tasks = args_obj.get('tasks')
                tool_ok = bool(fn == 'spawn_subagent' and isinstance(tasks, list) and len(tasks) >= 1 and
                               all(isinstance(x, dict) and all(k in x for k in
                                       ('task', 'context', 'expected_output')) for x in tasks))
                tool_info = dict(name=fn, args=args_obj, n_tasks=len(tasks) if isinstance(tasks, list) else 0)
            except Exception as e:
                tool_info = dict(name=fn, parse_error=f'{type(e).__name__}: {e}',
                                 raw=tc['function']['arguments'][:500])
        else:
            tool_info = dict(raw_content=rect['content'][:500])
        if tool_ok:
            tc = rect['tool_calls'][0]
            follow_msgs = [{'role': 'user', 'content': tool_prompt},
                           {'role': 'assistant', 'content': rect['content'],
                            'tool_calls': [{'id': tc.get('id') or 'call_0', 'type': 'function',
                                            'function': tc['function']}]},
                           {'role': 'tool', 'tool_call_id': tc.get('id') or 'call_0',
                            'content': json.dumps({'answer': 'Paris and Tokyo', 'status': 'ok'})},
                           {'role': 'user', 'content': 'Summarize the subagent answers in one short sentence.'}]
            code_f, res_f = post_json(port, {'messages': follow_msgs, 'tools': tools,
                                             'stream': True, 'temperature': 0.0,
                                             'max_tokens': 128}, stream=True)
            recf = sse_reconstruct(res_f)
            follow_ok = bool(code_f == 200 and recf['has_done'] and len(recf['content'].strip()) > 0)
        else:
            recf = {}; code_f = None; follow_ok = False
        ok_t = bool(code == 200 and tool_ok and follow_ok)
        C.append(out, dict(kind='live168', tier=args.tier, test='spawn_subagent_followup',
                           code=code, tool_info=tool_info, follow_code=code_f,
                           follow_reconstructed=recf, pass_=ok_t))
        all_ok = all_ok and ok_t
        # grammar JSON schema; test both thinking and non-thinking
        schema = {'type': 'object', 'properties': {'result': {'type': 'integer'},
                                                   'explanation': {'type': 'string'}},
                  'required': ['result', 'explanation'],
                  'additionalProperties': False}
        gram_rows = []
        for gi, (prompt, thinking) in enumerate([
                ('What is 3*7? Return JSON with result and explanation.', True),
                ('What is 2+2? Return JSON with result and explanation.', False),
                ('What is 10-3? Return JSON with result and explanation.', False)]):
            code_g, res_g = post_json(port, {
                'messages': [{'role': 'user', 'content': prompt}],
                'response_format': {'type': 'json_schema',
                                    'json_schema': {'name': 'city_info', 'strict': True,
                                                    'schema': schema}},
                'enable_thinking': thinking, 'stream': True, 'temperature': 0.0,
                'max_tokens': 512 if thinking else 192}, stream=True)
            recg = sse_reconstruct(res_g)
            valid = False; err = None
            try:
                obj = json.loads(recg['content'].strip())
                valid = bool(isinstance(obj, dict) and set(obj.keys()) == {'result', 'explanation'} and
                             isinstance(obj['result'], int) and not isinstance(obj['result'], bool) and
                             isinstance(obj['explanation'], str))
            except Exception as e:
                err = f'{type(e).__name__}: {e}'
            gram_rows.append(dict(prompt=prompt, thinking=thinking, code=code_g, content=recg['content'],
                                  valid=valid, error=err))
        ok_g = all(r['code'] == 200 and r['valid'] for r in gram_rows)
        C.append(out, dict(kind='live168', tier=args.tier, test='grammar_json_schema',
                           rows=gram_rows, pass_=ok_g)); all_ok = all_ok and ok_g
        # multimodal image SSE
        img = Image.new('RGB', (96, 96), (40, 120, 220))
        for x in range(24, 72):
            for y in range(24, 72):
                img.putpixel((x, y), (240, 200, 40))
        buf = io.BytesIO(); img.save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode()
        mm_body = {'messages': [{'role': 'user', 'content': [
                       {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                       {'type': 'text', 'text': 'What color is the square in the center? Answer briefly.'}]}],
                   'stream': True, 'temperature': 0.0, 'max_tokens': 64, 'enable_thinking': False}
        code_i, res_i = post_json(port, mm_body, stream=True, timeout=600)
        reci = sse_reconstruct(res_i)
        ok_i = bool(code_i == 200 and reci['has_done'] and len(reci['content'].strip()) > 0)
        C.append(out, dict(kind='live168', tier=args.tier, test='multimodal_sse', code=code_i,
                           reconstructed=reci, pass_=ok_i)); all_ok = all_ok and ok_i
        # non-stream smoke
        code_ns, body_ns = post_json(port, {'messages': [{'role': 'user', 'content': 'Say hi.'}],
                                            'stream': False, 'temperature': 0.0, 'max_tokens': 8})
        msg = ((body_ns.get('choices') or [{}])[0].get('message') or {}) if isinstance(body_ns, dict) else {}
        ok_ns = bool(code_ns == 200 and isinstance(msg.get('content'), str))
        C.append(out, dict(kind='live168', tier=args.tier, test='nonstream_smoke', code=code_ns,
                           message=msg, pass_=ok_ns)); all_ok = all_ok and ok_ns
        peak = poll.stop()
        peak_ok = bool(peak <= 14.800)
        C.append(out, dict(kind='live168', tier=args.tier, test='server_peak_vram',
                           peak_used_gib=round(peak, 4), pass_=peak_ok))
        all_ok = all_ok and peak_ok
        C.append(out, dict(kind='live168_summary', tier=args.tier, pass_all=bool(all_ok),
                           peak_used_gib=round(peak, 4), server_log=str(log)))
        print('[live168]', args.tier, 'PASS' if all_ok else 'FAIL', 'peak', round(peak, 4), flush=True)
    finally:
        try: poll.stop()
        except Exception: pass
        if proc is not None:
            stop_server(proc, lf)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
