"""exp163 v1.0 live loopback serving verification (auto all tiers + explicit dflash 3.00)."""
from __future__ import annotations
import os, sys, json, time, socket, subprocess, urllib.request, urllib.error, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common163 as C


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


def start_server(tier, mode, tag):
    ckpt = C.CKPT[tier]; port = free_port()
    log = C.WORK / f'serving163_{tag}.log'
    cmd = [C.PY, '-m', 'welq.cli', 'serve', '--checkpoint', str(ckpt), '--model-dir', str(ckpt),
           '--offload', 'tiered', '--vram-budget-gb', '14', '--ram-budget-gb', '32',
           '--host', '127.0.0.1', '--port', str(port), '--max-ctx', '4096', '--kv-dtype', 'bf16',
           '--default-max-tokens', '128', '--max-tokens', '256', '--spec-mode', str(mode)]
    env = os.environ.copy(); env['PYTHONPATH'] = str(ROOT); env['MALLOC_ARENA_MAX'] = '1'
    # Exercise the production CLI/server defaults (no benchmark-only overrides).
    for _k in ('WELQ_TIER_RUNTIME_RESERVE_GIB', 'WELQ_DYN_T1_BUDGET_GIB',
               'WELQ_DYN_T1_SAFETY_MB', 'WELQ_PF_RECENCY_MAX', 'WELQ_DFLASH_RESERVE',
               'WELQ_VERIFY_MS', 'WELQ_DFLASH_BASE_DRAFT', 'WELQ_DFLASH_NSTRONG_MIN',
               'WELQ_DFLASH_ADAPT', 'WELQ_DFLASH_LAZY', 'WELQ_DFLASH_PROBATION',
               'WELQ_DFLASH_LAZY_SHORT', 'WELQ_DFLASH_FUZZY'):
        env.pop(_k, None)
    lf = open(log, 'w')
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    ready = False; h = None
    for _ in range(1800):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError('server exited: ' + Path(log).read_text()[-2000:])
        try:
            h = get_json(f'http://127.0.0.1:{port}/health', timeout=5); ready = True; break
        except Exception:
            time.sleep(1.0)
    if not ready:
        try: proc.terminate(); proc.wait(timeout=20)
        except Exception: proc.kill()
        lf.close()
        raise RuntimeError('server not ready: ' + str(log))
    return proc, lf, port, h, log


def stop_server(proc, lf):
    try: proc.terminate(); proc.wait(timeout=20)
    except Exception:
        try: proc.kill()
        except Exception: pass
    try: lf.close()
    except Exception: pass


def append_test(out, **rec):
    rec.setdefault('kind', 'live_serving_test163')
    C.append(out, rec)


def run_auto_tier(tier, out):
    proc = lf = None
    try:
        proc, lf, port, health, log = start_server(tier, 'auto', f'auto_{C.TAG[tier]}')
        req = health.get('requested_spec_mode'); res = health.get('resolved_spec_mode')
        raw = health.get('raw_post_dflash_headroom_gib')
        ok_h = (req == 'auto' and res == 'lookup' and raw is not None and float(raw) < 1.0
                and bool(health.get('lookup_enabled')) and not bool(health.get('dflash_loaded')))
        append_test(out, tier=tier, test='health_auto_raw_headroom_lookup', health=health,
                    pass_=bool(ok_h), server_log=str(log))
        # /v1/models
        models = get_json(f'http://127.0.0.1:{port}/v1/models', timeout=10)
        ids = [x.get('id') for x in (models.get('data') or [])]
        append_test(out, tier=tier, test='v1_models',
                    pass_=bool(models.get('object') == 'list' and ids and
                               'nemochonk-nano-95b-welq' in ids), models=models)
        # invalid reasoning_effort -> HTTP 400
        bad_code, bad_body = post_json(port, {
            'messages': [{'role': 'user', 'content': 'hi'}],
            'reasoning_effort': 'invalid_mode', 'max_tokens': 4}, stream=False)
        append_test(out, tier=tier, test='reasoning_effort_validation',
                    status_code=bad_code, body=bad_body,
                    pass_=bool(bad_code == 400 and 'reasoning_effort' in json.dumps(bad_body)))
        # multi-turn chat
        msgs = [
            {'role': 'user', 'content': 'My name is Corban. Remember it.'},
            {'role': 'assistant', 'content': 'I will remember.'},
            {'role': 'user', 'content': 'What is my name? Answer in one short sentence.'},
        ]
        code, res_mt = post_json(port, {'messages': msgs, 'stream': True, 'temperature': 0.0,
                                        'max_tokens': 192}, stream=True)
        rec = sse_reconstruct(res_mt)
        ok_mt = (code == 200 and rec['has_done'] and rec['n_chunks'] > 2
                 and rec['finish_reason'] == 'stop'
                 and len(rec['content'].strip()) > 0
                 and '[THINK]' not in rec['content'] and '[/THINK]' not in rec['content']
                 and '[THINK]' not in rec['reasoning_content'])
        append_test(out, tier=tier, test='multi_turn_chat', status_code=code,
                    reconstructed=rec, pass_=bool(ok_mt))
        # reasoning_content separation stream + non-stream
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
        append_test(out, tier=tier, test='reasoning_content_separation',
                    nonstream_status=code_ns, nonstream_message=msg,
                    stream_status=code_ss, stream_reconstructed=rec_ss,
                    pass_=bool(ok_ns and ok_ss))
        # single tool call + role=tool follow-up
        tools = [{'type': 'function', 'function': {
            'name': 'get_weather', 'description': 'Get current weather for a city.',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                           'required': ['city']}}}]
        msgs_tool = [{'role': 'system', 'content': 'You are a helpful tool-using assistant.'},
                     {'role': 'user', 'content': 'Call get_weather for Paris. Use the tool directly.'}]
        code_t, res_t = post_json(port, {
            'messages': msgs_tool, 'tools': tools, 'stream': True,
            'temperature': 0.0, 'max_tokens': 192}, stream=True)
        rec_t = sse_reconstruct(res_t); calls = rec_t['tool_calls']
        args_ok = bool(calls and all(
            c.get('function', {}).get('name') == 'get_weather'
            and (lambda s: bool(s) and isinstance(json.loads(s), dict))(
                c.get('function', {}).get('arguments', ''))
            for c in calls))
        ok_call = (code_t == 200 and rec_t['has_done'] and rec_t['finish_reason'] == 'tool_calls'
                   and len(calls) >= 1 and args_ok)
        follow = None; ok_follow = False
        if ok_call:
            call = calls[0]
            msgs_follow = list(msgs_tool) + [
                {'role': 'assistant', 'content': rec_t['content'],
                 'reasoning_content': rec_t['reasoning_content'],
                 'tool_calls': [{'id': c['id'], 'type': 'function', 'function': c['function']}
                                for c in calls]},
                {'role': 'tool', 'tool_call_id': call['id'],
                 'content': '{"city": "Paris", "temperature_c": 18, "condition": "sunny"}'},
                {'role': 'user', 'content': 'Summarize that weather in one short sentence.'},
            ]
            code_f, res_f = post_json(port, {
                'messages': msgs_follow, 'tools': tools, 'stream': True,
                'temperature': 0.0, 'max_tokens': 192}, stream=True)
            follow = sse_reconstruct(res_f); follow['status_code'] = code_f
            ok_follow = (code_f == 200 and follow['has_done'] and follow['finish_reason'] == 'stop'
                         and len(follow['content'].strip()) > 0
                         and '[TOOL_RESULTS]' not in follow['content']
                         and '[THINK]' not in follow['content'])
        append_test(out, tier=tier, test='tool_call_then_result_followup',
                    call_status=code_t, call_reconstructed=rec_t, call_ok=bool(ok_call),
                    follow=follow, pass_=bool(ok_call and ok_follow))
        # parallel tool calls + role=tool follow-up
        tools2 = [
            {'type': 'function', 'function': {
                'name': 'get_weather', 'description': 'Get current weather for a city.',
                'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                               'required': ['city']}}},
            {'type': 'function', 'function': {
                'name': 'get_time', 'description': 'Get current time in a timezone.',
                'parameters': {'type': 'object', 'properties': {'tz': {'type': 'string'}},
                               'required': ['tz']}}},
        ]
        msgs_par = [
            {'role': 'system', 'content': 'You are a helpful tool-using assistant. When asked for two tools in parallel, emit both tool calls in one turn.'},
            {'role': 'user', 'content': 'Call get_weather for Paris and get_time for UTC in parallel. Use both tools directly.'},
        ]
        code_p, res_p = post_json(port, {
            'messages': msgs_par, 'tools': tools2, 'stream': True,
            'temperature': 0.0, 'max_tokens': 256}, stream=True)
        rec_p = sse_reconstruct(res_p); pcalls = rec_p['tool_calls']
        pnames = [c.get('function', {}).get('name') for c in pcalls]
        pargs_ok = bool(pcalls) and all(
            (lambda s: bool(s) and isinstance(json.loads(s), dict))(
                c.get('function', {}).get('arguments', '')) for c in pcalls)
        ok_par = (code_p == 200 and rec_p['has_done'] and rec_p['finish_reason'] == 'tool_calls'
                  and len(pcalls) >= 2 and 'get_weather' in pnames and 'get_time' in pnames
                  and pargs_ok)
        follow_p = None; ok_follow_p = False
        if ok_par:
            msgs_pf = list(msgs_par) + [
                {'role': 'assistant', 'content': rec_p['content'],
                 'reasoning_content': rec_p['reasoning_content'],
                 'tool_calls': [{'id': c['id'], 'type': 'function', 'function': c['function']}
                                for c in pcalls]},
            ]
            for c in pcalls:
                nm = c.get('function', {}).get('name')
                cont = ('{"city": "Paris", "temperature_c": 18, "condition": "sunny"}'
                        if nm == 'get_weather' else '{"tz": "UTC", "time": "12:00"}')
                msgs_pf.append({'role': 'tool', 'tool_call_id': c['id'], 'content': cont})
            msgs_pf.append({'role': 'user', 'content': 'Summarize both results in one short sentence.'})
            code_pf, res_pf = post_json(port, {
                'messages': msgs_pf, 'tools': tools2, 'stream': True,
                'temperature': 0.0, 'max_tokens': 192}, stream=True)
            follow_p = sse_reconstruct(res_pf); follow_p['status_code'] = code_pf
            ok_follow_p = (code_pf == 200 and follow_p['has_done']
                           and follow_p['finish_reason'] == 'stop'
                           and len(follow_p['content'].strip()) > 0
                           and '[THINK]' not in follow_p['content']
                           and '[TOOL_RESULTS]' not in follow_p['content'])
        append_test(out, tier=tier, test='parallel_tool_calls_followup',
                    call_status=code_p, call_reconstructed=rec_p, call_ok=bool(ok_par),
                    follow=follow_p, pass_=bool(ok_par and ok_follow_p))
    finally:
        if proc is not None:
            stop_server(proc, lf)


def run_dflash_smoke(tier, out):
    proc = lf = None
    try:
        proc, lf, port, health, log = start_server(tier, 'dflash', f'dflash_{C.TAG[tier]}')
        req = health.get('requested_spec_mode'); res = health.get('resolved_spec_mode')
        raw = health.get('raw_post_dflash_headroom_gib')
        ok_h = bool(req == 'dflash' and res == 'dflash' and raw is not None and float(raw) < 1.0
                    and bool(health.get('lookup_enabled')))
        append_test(out, tier=tier, test='dflash_smoke_health', health=health,
                    pass_=bool(ok_h))
        code, body = post_json(port, {
            'messages': [{'role': 'user', 'content': 'What is 2 + 2? Answer briefly.'}],
            'stream': True, 'temperature': 0.0, 'max_tokens': 128}, stream=True)
        rec = sse_reconstruct(body)
        ok_out = (code == 200 and rec['has_done'] and rec['finish_reason'] == 'stop'
                  and len(rec['content'].strip()) > 0
                  and '[THINK]' not in rec['content'])
        append_test(out, tier=tier, test='dflash_smoke_chat_http200',
                    status_code=code, reconstructed=rec, pass_=bool(ok_out))
        health2 = get_json(f'http://127.0.0.1:{port}/health', timeout=10)
        ok_h2 = bool(health2.get('resolved_spec_mode') == 'dflash'
                     and health2.get('requested_spec_mode') == 'dflash'
                     and bool(health2.get('dflash_loaded')))
        append_test(out, tier=tier, test='dflash_smoke_health_after', health=health2,
                    pass_=bool(ok_h2))
    finally:
        if proc is not None:
            stop_server(proc, lf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--auto-tiers', default='2.50,2.80,3.00')
    ap.add_argument('--dflash-smoke', default='3.00')
    ap.add_argument('--out', default=str(C.RES / 'step5_live_serving163.jsonl'))
    args = ap.parse_args()
    out = Path(args.out); out.unlink(missing_ok=True)
    for t in [x.strip() for x in args.auto_tiers.split(',') if x.strip()]:
        run_auto_tier(t, out)
    for t in [x.strip() for x in args.dflash_smoke.split(',') if x.strip()]:
        run_dflash_smoke(t, out)
    allrows = C.rows(out)
    tests = [r for r in allrows if r.get('kind') == 'live_serving_test163']
    ok = bool(tests) and all(r.get('pass_') for r in tests)
    C.append(out, dict(kind='live_serving_summary163', tests=len(tests), pass_all=bool(ok)))
    print('LIVE_SERVING163', 'PASS' if ok else 'FAIL', len(tests), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
