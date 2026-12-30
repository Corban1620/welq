"""exp161 Part A live loopback serving tests: multi-turn, reasoning/content split, tool flow."""
from __future__ import annotations
import os, sys, json, time, socket, subprocess, urllib.request, urllib.error, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import common162 as C


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


def get_json(url, timeout=20):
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
                cur = calls.setdefault(idx, {
                    'id': '', 'type': 'function',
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


def run_tier(tier, out, server_spec_mode='off'):
    ckpt = C.CKPT[tier]; port = free_port()
    log = C.WORK / f'serving162_{C.TAG[tier]}.log'
    cmd = [C.PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(ckpt), '--model-dir', str(ckpt),
           '--offload', 'tiered', '--vram-budget-gb', '14', '--ram-budget-gb', '32',
           '--host', '127.0.0.1', '--port', str(port), '--max-ctx', '1024', '--kv-dtype', 'bf16',
           '--default-max-tokens', '128', '--max-tokens', '256', '--spec-mode', str(server_spec_mode)]
    env = os.environ.copy(); env['PYTHONPATH'] = str(ROOT); env['MALLOC_ARENA_MAX'] = '1'
    with open(log, 'w') as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(1800):
            if proc.poll() is not None:
                raise RuntimeError('server exited: ' + Path(log).read_text()[-2000:])
            try:
                h = get_json(f'http://127.0.0.1:{port}/health', timeout=5); ready = True; break
            except Exception:
                time.sleep(1.0)
        assert ready, 'server not ready'
        health = get_json(f'http://127.0.0.1:{port}/health', timeout=5)
        C.append(out, dict(kind='live_serving_test162', tier=tier, test='server_spec_mode_health',
                           server_spec_mode=server_spec_mode, health_spec_mode=health.get('spec_mode'),
                           lookup_enabled=health.get('lookup_enabled'),
                           dflash_loaded=health.get('dflash_loaded'),
                           pass_=bool(
                               (server_spec_mode == 'off' and health.get('spec_mode') == 'off')
                               or (server_spec_mode == 'lookup' and health.get('spec_mode') == 'lookup'
                                   and health.get('lookup_enabled') and not health.get('dflash_loaded'))
                               or (server_spec_mode == 'auto' and health.get('spec_mode') in ('lookup', 'dflash'))
                               or (server_spec_mode == 'dflash' and health.get('spec_mode') == 'dflash'))))
        # Basic invalid reasoning_effort validation (400, no crash)
        bad_code, bad_body = post_json(port, {
            'messages': [{'role': 'user', 'content': 'hi'}],
            'reasoning_effort': 'invalid_mode', 'max_tokens': 4}, stream=False)
        C.append(out, dict(kind='live_serving_test162', tier=tier, test='reasoning_effort_validation',
                           status_code=bad_code, body=bad_body,
                           pass_=bool(bad_code == 400 and 'reasoning_effort' in json.dumps(bad_body))))
        # 1) multi-turn chat, including prior assistant turn without reasoning
        msgs = [
            {'role': 'user', 'content': 'My name is Corban. Remember it.'},
            {'role': 'assistant', 'content': 'I will remember.'},
            {'role': 'user', 'content': 'What is my name? Answer in one short sentence.'},
        ]
        code, res = post_json(port, {'messages': msgs, 'stream': True, 'temperature': 0.0,
                                     'max_tokens': 192}, stream=True)
        rec = sse_reconstruct(res)
        ok_mt = (code == 200 and rec['has_done'] and rec['n_chunks'] > 2
                 and rec['finish_reason'] == 'stop'
                 and len(rec['content'].strip()) > 0
                 and '[THINK]' not in rec['content'] and '[/THINK]' not in rec['content']
                 and '[THINK]' not in rec['reasoning_content'])
        C.append(out, dict(kind='live_serving_test162', tier=tier, test='multi_turn_chat',
                           status_code=code, reconstructed=rec, health=health,
                           pass_=bool(ok_mt)))
        # 2) reasoning_content/content separation, streaming and non-streaming
        code_ns, body_ns = post_json(port, {
            'messages': [{'role': 'user', 'content': 'What is 2 + 2? Answer briefly.'}],
            'stream': False, 'temperature': 0.0, 'max_tokens': 128}, stream=False)
        msg = ((body_ns.get('choices') or [{}])[0].get('message') or {}) if isinstance(body_ns, dict) else {}
        ok_ns = (code_ns == 200 and 'reasoning_content' in msg and 'content' in msg
                 and msg.get('reasoning_content', '').strip() != ''
                 and '[THINK]' not in msg.get('content', '')
                 and '[THINK]' not in msg.get('reasoning_content', '')
                 and '[TOOL_CALLS]' not in msg.get('content', ''))
        code_ss, res_ss = post_json(port, {
            'messages': [{'role': 'user', 'content': 'What is 2 + 2? Answer briefly.'}],
            'stream': True, 'temperature': 0.0, 'max_tokens': 128}, stream=True)
        rec_ss = sse_reconstruct(res_ss)
        ok_ss = (code_ss == 200 and rec_ss['has_done']
                 and len(rec_ss['reasoning_content'].strip()) > 0
                 and '[THINK]' not in rec_ss['reasoning_content']
                 and '[THINK]' not in rec_ss['content']
                 and rec_ss['finish_reason'] == 'stop')
        C.append(out, dict(kind='live_serving_test162', tier=tier,
                           test='reasoning_content_separation',
                           nonstream_status=code_ns, nonstream_message=msg,
                           stream_status=code_ss, stream_reconstructed=rec_ss,
                           pass_=bool(ok_ns and ok_ss)))
        # 3) tool-call request -> tool-result follow-up turn
        tools = [{'type': 'function', 'function': {
            'name': 'get_weather', 'description': 'Get current weather for a city.',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                           'required': ['city']}}}]
        msgs_tool = [{'role': 'system', 'content': 'You are a helpful tool-using assistant.'},
                     {'role': 'user',
                      'content': 'Call get_weather for Paris. Use the tool directly.'}]
        code_t, res_t = post_json(port, {
            'messages': msgs_tool, 'tools': tools, 'stream': True,
            'temperature': 0.0, 'max_tokens': 192}, stream=True)
        rec_t = sse_reconstruct(res_t)
        calls = rec_t['tool_calls']
        args_ok = bool(calls and all(
            c.get('function', {}).get('name') == 'get_weather'
            and (lambda s: bool(s) and isinstance(json.loads(s), dict))(
                c.get('function', {}).get('arguments', ''))
            for c in calls))
        ok_call = (code_t == 200 and rec_t['has_done'] and rec_t['finish_reason'] == 'tool_calls'
                   and len(calls) >= 1 and args_ok)
        follow = None
        ok_follow = False
        if ok_call:
            call = calls[0]
            msgs_follow = list(msgs_tool) + [
                {'role': 'assistant', 'content': rec_t['content'],
                 'reasoning_content': rec_t['reasoning_content'],
                 'tool_calls': [{'id': c['id'], 'type': 'function',
                                 'function': c['function']} for c in calls]},
                {'role': 'tool', 'tool_call_id': call['id'],
                 'content': '{"city": "Paris", "temperature_c": 18, "condition": "sunny"}'},
                {'role': 'user', 'content': 'Summarize that weather in one short sentence.'},
            ]
            code_f, res_f = post_json(port, {
                'messages': msgs_follow, 'tools': tools, 'stream': True,
                'temperature': 0.0, 'max_tokens': 192}, stream=True)
            follow = sse_reconstruct(res_f)
            ok_follow = (code_f == 200 and follow['has_done']
                         and follow['finish_reason'] == 'stop'
                         and len(follow['content'].strip()) > 0
                         and '[TOOL_RESULTS]' not in follow['content']
                         and '[THINK]' not in follow['content'])
            follow['status_code'] = code_f
        C.append(out, dict(kind='live_serving_test162', tier=tier,
                           test='tool_call_then_result_followup',
                           call_status=code_t, call_reconstructed=rec_t,
                           call_ok=bool(ok_call), follow=follow,
                           pass_=bool(ok_call and ok_follow)))
    finally:
        proc.terminate()
        try: proc.wait(timeout=20)
        except Exception: proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.50,2.80,3.00')
    ap.add_argument('--out', default=str(C.RES / 'step4_live_serving162.jsonl'))
    ap.add_argument('--server-spec-mode', choices=['auto', 'dflash', 'lookup', 'off'], default='off')
    ap.add_argument('--append', action='store_true')
    args = ap.parse_args()
    out = Path(args.out)
    if not args.append:
        out.unlink(missing_ok=True)
    elif out.exists():
        # Keep durable per-test rows; drop stale summaries before appending a new one.
        keep = [r for r in C.rows(out) if r.get('kind') != 'live_serving_summary162']
        out.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in keep))
    for t in [x.strip() for x in args.tiers.split(',') if x.strip()]:
        run_tier(t, out, args.server_spec_mode)
    allrows = C.rows(out)
    tests = [r for r in allrows if r.get('kind') == 'live_serving_test162']
    ok = bool(tests) and all(r.get('pass_') for r in tests)
    C.append(out, dict(kind='live_serving_summary162', tests=len(tests),
                       pass_all=bool(ok)))
    print('LIVE_SERVING162', 'PASS' if ok else 'FAIL', len(tests), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
