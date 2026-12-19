"""exp130 Step 4: live loopback production-server acceptance test on v127+MTP+PrefixCache."""
from __future__ import annotations
import os, sys, json, time, argparse, subprocess, http.client, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt130/scripts')]
from common130 import V127, MTP, RES, load_tok
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
OUT = RES / 'step4_server130.jsonl'
PORT = 18130


def post(port, body, headers=None, timeout=300):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    hdr = {'Content-Type': 'application/json'}
    if headers:
        hdr.update(headers)
    conn.request('POST', '/v1/chat/completions', body=json.dumps(body), headers=hdr)
    return conn, conn.getresponse()


def get(port, path, timeout=10):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    conn.request('GET', path)
    resp = conn.getresponse()
    raw = resp.read()
    return resp.status, json.loads(raw)


def stream_req(port, body, headers=None):
    t0 = time.perf_counter()
    conn, resp = post(port, body, headers=headers)
    assert resp.status == 200, (resp.status, resp.read()[:1000])
    first_ms = None; content = []; reasoning = []; calls = {}
    finish = None; usage = None; chunks = 0; done = False
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.decode('utf-8').strip()
        if not line.startswith('data: '):
            continue
        payload = line[6:]
        if payload == '[DONE]':
            done = True; break
        obj = json.loads(payload); chunks += 1
        if obj.get('usage'):
            usage = obj['usage']
        for ch in obj.get('choices') or []:
            delta = ch.get('delta') or {}
            if ch.get('finish_reason') is not None:
                finish = ch['finish_reason']
            nonempty = False
            if isinstance(delta.get('reasoning_content'), str) and delta['reasoning_content']:
                reasoning.append(delta['reasoning_content']); nonempty = True
            if isinstance(delta.get('content'), str) and delta['content']:
                content.append(delta['content']); nonempty = True
            if delta.get('tool_calls'):
                nonempty = True
                for tc in delta['tool_calls']:
                    idx = int(tc.get('index', 0))
                    slot = calls.setdefault(idx, {'id': '', 'type': 'function',
                                                  'function': {'name': '', 'arguments': ''}})
                    if tc.get('id'): slot['id'] = tc['id']
                    if tc.get('type'): slot['type'] = tc['type']
                    fn = tc.get('function') or {}
                    if fn.get('name'): slot['function']['name'] += fn['name']
                    if fn.get('arguments'): slot['function']['arguments'] += fn['arguments']
            if nonempty and first_ms is None:
                first_ms = (time.perf_counter() - t0) * 1000.0
    total_s = time.perf_counter() - t0
    resp.close(); conn.close()
    return dict(first_ms=round(first_ms, 3) if first_ms is not None else None,
                total_s=round(total_s, 4), chunks=chunks, done=done, content=''.join(content),
                reasoning=''.join(reasoning), tool_calls=[calls[k] for k in sorted(calls)],
                finish_reason=finish, usage=usage)


def nonstream_req(port, body, headers=None):
    t0 = time.perf_counter()
    conn, resp = post(port, body, headers=headers)
    raw = resp.read(); dt = time.perf_counter() - t0
    conn.close()
    assert resp.status == 200, (resp.status, raw[:1000])
    return json.loads(raw), dt


def validate_tool_calls(calls):
    ok = isinstance(calls, list) and len(calls) > 0
    if not ok:
        return False
    for c in calls:
        if c.get('type') != 'function' or not isinstance(c.get('id'), str) or not c['id']:
            return False
        fn = c.get('function') or {}
        if not isinstance(fn.get('name'), str) or not fn['name']:
            return False
        if not isinstance(fn.get('arguments'), str):
            return False
        try:
            _ = json.loads(fn['arguments'])
        except Exception:
            return False
    return True


def make_long_user(tok, target=1900):
    para = ("Please review this Python agent service module. It reads a JSON configuration, validates "
            "filesystem paths, retries HTTP requests with exponential backoff, logs structured events, "
            "and returns a typed result object. Point out the most important correctness and security "
            "issues, then give a concise summary of the fixes. ")
    text = ''
    while len(tok.encode(text, add_special_tokens=False)) < target:
        text += para
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=PORT)
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args(); out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    tok, md = load_tok()
    env = os.environ.copy(); env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    logdir = ROOT / 'exp_opt/exp_opt130/work'; logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / 'server_step4.log'
    cmd = [PY, '-m', 'welq.server', '--checkpoint', str(V127), '--port', str(args.port),
           '--max-ctx', '8192', '--kv-dtype', 'bf16', '--draft-k', '2', '--enable-thinking',
           '--mtp', '--mtp-path', str(MTP)]
    t0 = time.time(); f = open(log, 'w')
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        ready = False; t_ready = None; health = None
        for _ in range(400):
            if proc.poll() is not None:
                raise RuntimeError('server exited rc=%s\n%s' % (proc.returncode, log.read_text()[-4000:]))
            try:
                st, h = get(args.port, '/health')
                if st == 200:
                    ready = True; t_ready = time.time() - t0; health = h; break
            except Exception:
                pass
            time.sleep(0.5)
        assert ready, 'health timeout'
        health_keys_ok = all(k in health for k in ('checkpoint', 'kv_dtype', 'max_ctx', 'mtp_enabled',
                                                   'prefix_cache_hits', 'vram_gib'))
        assert health_keys_ok, health
        assert health['mtp_enabled'] and health['max_ctx'] == 8192, health
        print('[step4] server ready %.2fs health=%s' % (t_ready, json.dumps(health)), flush=True)
        # 1) short-prompt SSE fast path
        short_body = dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'Say hi.'}],
                          reasoning_effort='off', temperature=0.0, max_tokens=8, stream=True)
        short = stream_req(args.port, short_body)
        short_prompt_tokens = short['usage']['prompt_tokens']
        short_usage_ok = all(k in (short['usage'] or {}) for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens'))
        print('[step4] short', json.dumps({k: short[k] for k in ('first_ms','content','reasoning','finish_reason','usage')}), flush=True)
        # 2) multi-turn Turn1 ~2K then Turn2 +~64 cached vs cold bypass
        long_user = make_long_user(tok, 1880)
        sysmsg = {'role': 'system', 'content': 'You are a concise coding assistant.'}
        messages1 = [sysmsg, {'role': 'user', 'content': long_user +
                              ' Reply in at most three short sentences.'}]
        t1_body = dict(model='qwen4-35b-welq', messages=messages1, reasoning_effort='off',
                       temperature=0.0, max_tokens=40, stream=True)
        t1 = stream_req(args.port, t1_body)
        turn1_pt = t1['usage']['prompt_tokens']
        resp1 = t1['content']
        messages2 = messages1 + [{'role': 'assistant', 'content': resp1},
                                 {'role': 'user', 'content': 'Now list two concrete edge cases for this service and mention one test for each.'}]
        t2_body = dict(model='qwen4-35b-welq', messages=messages2, reasoning_effort='off',
                       temperature=0.0, max_tokens=32, stream=True)
        t2 = stream_req(args.port, t2_body)
        turn2_pt = t2['usage']['prompt_tokens']
        t2_cached_tokens = t2['usage']['cached_tokens']
        t2_cold = stream_req(args.port, t2_body, headers={'X-Welq-Bypass-Cache': '1'})
        t2_cold_cached_tokens = t2_cold['usage']['cached_tokens']
        content_match = bool(t2['content'] == t2_cold['content'] and len(t2['content']) > 0)
        print('[step4] turn1 pt=%d ttft=%.1f content=%r' % (turn1_pt, t1['first_ms'], resp1[:120]), flush=True)
        print('[step4] turn2 pt=%d cached=%d ttft=%.1f cold=%.1f match=%s content=%r' % (
            turn2_pt, t2_cached_tokens, t2['first_ms'], t2_cold['first_ms'], content_match, t2['content'][:120]), flush=True)
        # 3) thinking + tool call (non-stream + stream) and request toggle (enable_thinking false)
        tools = [{'type': 'function', 'function': {
            'name': 'get_weather', 'description': 'Get the current weather for a city',
            'parameters': {'type': 'object', 'properties': {
                'city': {'type': 'string', 'description': 'City name'},
                'units': {'type': 'string', 'enum': ['c', 'f']}}, 'required': ['city']}}}]
        tool_msgs = [{'role': 'system', 'content': 'You are a helpful assistant that uses tools when needed.'},
                     {'role': 'user', 'content': 'What is the weather in Paris right now? Call get_weather with city Paris and units c.'}]
        tool_body = dict(model='qwen4-35b-welq', messages=tool_msgs, tools=tools,
                         reasoning_effort='high', temperature=0.0, max_tokens=192, stream=False)
        tool_ns, tool_ns_dt = nonstream_req(args.port, tool_body)
        msg_ns = tool_ns['choices'][0]['message']
        calls_ns = msg_ns.get('tool_calls') or []
        ns_calls_ok = validate_tool_calls(calls_ns)
        ns_reason_ok = isinstance(msg_ns.get('reasoning_content'), str) and len(msg_ns['reasoning_content'].strip()) > 0
        ns_usage_ok = all(k in tool_ns.get('usage', {}) for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens'))
        tool_s_body = dict(tool_body); tool_s_body['stream'] = True
        tool_s = stream_req(args.port, tool_s_body)
        calls_s = tool_s['tool_calls']
        s_calls_ok = validate_tool_calls(calls_s)
        s_reason_ok = len(tool_s['reasoning'].strip()) > 0
        s_usage_ok = all(k in (tool_s['usage'] or {}) for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens'))
        # request toggle: enable_thinking false
        off_body = dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'What is 2+2? Answer briefly.'}],
                        enable_thinking=False, temperature=0.0, max_tokens=24, stream=False)
        off_ns, off_dt = nonstream_req(args.port, off_body)
        off_msg = off_ns['choices'][0]['message']
        toggle_off_ok = bool(off_msg.get('reasoning_content') == '' and isinstance(off_msg.get('content'), str)
                             and len(off_msg['content'].strip()) > 0)
        # health after requests
        st, health2 = get(args.port, '/health')
        health2_ok = (st == 200 and health2.get('prefix_cache_hits', 0) > 0 and
                      all(k in health2 for k in ('checkpoint', 'kv_dtype', 'max_ctx', 'mtp_enabled',
                                                 'prefix_cache_hits', 'vram_gib')))
        rec = dict(kind='step4_server130', ckpt='v127', checkpoint=str(health.get('checkpoint', V127)),
                   kv_dtype=str(health.get('kv_dtype', 'bf16')), max_ctx=int(health.get('max_ctx', 8192)),
                   mtp_enabled=bool(health['mtp_enabled']), server_ready_s=round(t_ready, 3),
                   health_keys_ok=bool(health_keys_ok),
                   short_prompt_tokens=int(short_prompt_tokens),
                   short_sse_ttft_ms=short['first_ms'],
                   short_usage_ok=bool(short_usage_ok),
                   short_content=short['content'],
                   pass_short_ttft=bool(short['first_ms'] is not None and short['first_ms'] <= 220.0),
                   turn1_prompt_tokens=int(turn1_pt),
                   turn1_ttft_ms=t1['first_ms'],
                   turn2_prompt_tokens=int(turn2_pt),
                   turn2_prompt_delta=int(turn2_pt - turn1_pt),
                   turn2_cached_tokens=int(t2_cached_tokens),
                   turn2_ttft_ms=t2['first_ms'],
                   turn2_cold_ttft_ms=t2_cold['first_ms'],
                   turn2_cold_cached_tokens=int(t2_cold_cached_tokens),
                   turn2_speedup=round((t2_cold['first_ms'] or 0) / max(1e-6, t2['first_ms'] or 0), 3),
                   turn2_content_match=bool(content_match),
                   turn2_content=t2['content'],
                   turn2_cold_content=t2_cold['content'],
                   pass_turn2_cache=bool(t2_cached_tokens > 0 and t2['first_ms'] <= 350.0 and content_match),
                   tool_ns_reasoning_nonempty=bool(ns_reason_ok),
                   tool_ns_reasoning=msg_ns.get('reasoning_content', '')[:600],
                   tool_ns_content=msg_ns.get('content', ''),
                   tool_ns_tool_calls=calls_ns,
                   tool_ns_calls_valid=bool(ns_calls_ok),
                   tool_ns_finish=tool_ns['choices'][0].get('finish_reason'),
                   tool_ns_usage_ok=bool(ns_usage_ok),
                   tool_s_reasoning_nonempty=bool(s_reason_ok),
                   tool_s_reasoning=tool_s['reasoning'][:600],
                   tool_s_content=tool_s['content'],
                   tool_s_tool_calls=calls_s,
                   tool_s_calls_valid=bool(s_calls_ok),
                   tool_s_finish=tool_s['finish_reason'],
                   tool_s_usage_ok=bool(s_usage_ok),
                   pass_tools=bool(ns_calls_ok and ns_reason_ok and ns_usage_ok and s_calls_ok and s_reason_ok and s_usage_ok),
                   toggle_off_ok=bool(toggle_off_ok),
                   toggle_off_content=off_msg.get('content', ''),
                   health_after=health2,
                   pass_health=bool(health2_ok),
                   pass_all=bool(health_keys_ok and short['first_ms'] is not None and short['first_ms'] <= 220.0
                                 and short_usage_ok and t2_cached_tokens > 0 and t2['first_ms'] <= 350.0
                                 and content_match and ns_calls_ok and ns_reason_ok and ns_usage_ok
                                 and s_calls_ok and s_reason_ok and s_usage_ok and toggle_off_ok and health2_ok))
        print(json.dumps(rec, sort_keys=True), flush=True)
        with open(out, 'a') as fh:
            fh.write(json.dumps(rec, sort_keys=True) + '\n')
    finally:
        try:
            proc.terminate(); proc.wait(timeout=20)
        except Exception:
            try: proc.kill()
            except Exception: pass
        f.close()


if __name__ == '__main__':
    main()
