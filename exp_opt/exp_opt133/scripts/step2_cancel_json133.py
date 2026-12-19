"""exp133 Step 2D: SSE client-disconnect cancellation + serialized follow-up,
and response_format JSON mode (json_object + typed json_schema) 5/5 loopback."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt133/scripts')]
from common133 import RES, ServerHandle, append
from welq.server import validate_json_response

OUT = RES / 'step2_cancel_json133.jsonl'


def type_ok(v, t):
    if isinstance(t, list):
        return any(type_ok(v, x) for x in t)
    if t == 'string': return isinstance(v, str)
    if t == 'integer': return isinstance(v, int) and not isinstance(v, bool)
    if t == 'number': return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == 'boolean': return isinstance(v, bool)
    if t == 'null': return v is None
    if t == 'array': return isinstance(v, list)
    if t == 'object': return isinstance(v, dict)
    return True


def schema_keys_ok(obj, schema):
    if not isinstance(obj, dict) or not isinstance(schema, dict):
        return False
    req = schema.get('required') or []
    for k in req:
        if k not in obj:
            return False
    props = schema.get('properties') or {}
    for k, sub in props.items():
        if k in obj:
            t = sub.get('type') if isinstance(sub, dict) else None
            if t is not None:
                if not type_ok(obj[k], t):
                    return False
                if t == 'object' and isinstance(sub.get('properties'), dict):
                    if not schema_keys_ok(obj[k], sub):
                        return False
                if t == 'array' and isinstance(sub.get('items'), dict):
                    it = sub['items']
                    for el in obj[k]:
                        if 'type' in it and not type_ok(el, it['type']):
                            return False
                        if it.get('type') == 'object' and isinstance(it.get('properties'), dict):
                            if not schema_keys_ok(el, it):
                                return False
    return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=18953)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    srv = ServerHandle(args.port, [], log_name='step2_cancel_json133_server.log')
    try:
        # ---- 1) client-disconnect cancellation ----
        body = dict(model='qwen4-35b-welq',
                    messages=[{'role': 'user', 'content': 'Write a very long detailed essay about distributed systems. Continue for many paragraphs.'}],
                    reasoning_effort='off', temperature=0.6, top_p=0.95, max_tokens=512, stream=True)
        r_abort = srv.post_sse(body, close_after=10, close_socket=True)
        t_close = time.perf_counter()
        h = None; abort_ms = None
        for _ in range(400):
            try:
                h = srv.health()
                if int(h.get('cancelled_requests', 0)) >= 1:
                    abort_ms = (time.perf_counter() - t_close) * 1000.0
                    break
            except Exception:
                pass
            time.sleep(0.005)
        if h is None:
            h = srv.health()
        # immediate follow-up must be 200 OK and coherent
        follow_body = dict(model='qwen4-35b-welq',
                           messages=[{'role': 'user', 'content': 'What is 2+2? Reply with only the number.'}],
                           reasoning_effort='off', temperature=0.0, max_tokens=16, stream=False)
        r_follow = srv.post_nonstream(follow_body)
        follow_ok = bool(r_follow['status'] == 200 and '4' in r_follow['content'])
        rec_cancel = dict(kind='cancel133', chunks_before_close=r_abort.get('chunks'),
                          close_total_s=round(r_abort.get('total_s', 0.0), 3),
                          abort_wall_ms=round(abort_ms, 3) if abort_ms is not None else None,
                          cancel_ms_server=h.get('last_cancel_ms'),
                          tokens_generated=int(h.get('last_cancel_tokens', 0)),
                          steps_after_cancel=int(h.get('last_cancel_steps', 0)),
                          follow_status=r_follow['status'],
                          follow_content=r_follow['content'][:120],
                          follow_ok=follow_ok,
                          cancelled_requests=int(h.get('cancelled_requests', 0)),
                          queued_requests=int(h.get('queued_requests', 0)),
                          pass_all=bool(abort_ms is not None and abort_ms <= 100.0 and
                                        float(h.get('last_cancel_ms', 99.0)) <= 100.0 and
                                        int(h.get('last_cancel_tokens', 999)) < 25 and
                                        int(h.get('last_cancel_steps', 99)) <= 2 and follow_ok))
        append(OUT, rec_cancel)
        print('[cancel133]', {k: rec_cancel[k] for k in ('abort_wall_ms','cancel_ms_server','tokens_generated',
              'steps_after_cancel','follow_status','follow_ok','pass_all')}, flush=True)

        # ---- 2) JSON mode: 5 diverse requests ----
        cases = [
            dict(mode='json_object', stream=False,
                 messages=[{'role': 'user', 'content': 'Return a small JSON object describing a greeting.'}],
                 response_format={'type': 'json_object'}),
            dict(mode='json_schema_simple', stream=False,
                 messages=[{'role': 'user', 'content': 'Return JSON with a name, count and enabled flag.'}],
                 response_format={'type': 'json_schema', 'json_schema': {'name': 'simple', 'strict': True,
                     'schema': {'type': 'object', 'additionalProperties': False,
                                'properties': {'name': {'type': 'string'},
                                               'count': {'type': 'integer'},
                                               'enabled': {'type': 'boolean'}},
                                'required': ['name', 'count', 'enabled']}}}),
            dict(mode='json_schema_nested', stream=True,
                 messages=[{'role': 'user', 'content': 'Return a nested JSON profile object.'}],
                 response_format={'type': 'json_schema', 'json_schema': {'name': 'nested', 'strict': True,
                     'schema': {'type': 'object', 'additionalProperties': False,
                                'properties': {
                                    'user': {'type': 'object', 'additionalProperties': False,
                                             'properties': {'name': {'type': 'string'},
                                                            'age': {'type': 'integer'}},
                                             'required': ['name', 'age']},
                                    'tags': {'type': 'array', 'items': {'type': 'string'}},
                                    'score': {'type': 'number'},
                                    'verified': {'type': 'boolean'}},
                                'required': ['user', 'tags', 'score', 'verified']}}}),
            dict(mode='json_schema_array_objects', stream=False,
                 messages=[{'role': 'user', 'content': 'Return a JSON report containing a list of records.'}],
                 response_format={'type': 'json_schema', 'json_schema': {'name': 'report', 'strict': True,
                     'schema': {'type': 'object', 'additionalProperties': False,
                                'properties': {
                                    'title': {'type': 'string'},
                                    'records': {'type': 'array', 'items': {
                                        'type': 'object', 'additionalProperties': False,
                                        'properties': {'id': {'type': 'integer'},
                                                       'label': {'type': 'string'}},
                                        'required': ['id', 'label']}}},
                                'required': ['title', 'records']}}}),
            dict(mode='json_schema_enum_const', stream=False,
                 messages=[{'role': 'user', 'content': 'Return JSON with a status enum and metrics.'}],
                 response_format={'type': 'json_schema', 'json_schema': {'name': 'status', 'strict': True,
                     'schema': {'type': 'object', 'additionalProperties': False,
                                'properties': {
                                    'status': {'type': 'string', 'enum': ['ok', 'warn', 'fail']},
                                    'latency_ms': {'type': 'number'},
                                    'retries': {'type': 'integer'},
                                    'nested': {'type': 'object', 'additionalProperties': False,
                                               'properties': {'ready': {'type': 'boolean'}},
                                               'required': ['ready']}},
                                'required': ['status', 'latency_ms', 'retries', 'nested']}}}),
        ]
        rows = []
        for i, c in enumerate(cases):
            rf = c['response_format']
            req = dict(model='qwen4-35b-welq', messages=c['messages'], reasoning_effort='off',
                       temperature=0.0, max_tokens=256, stream=c['stream'], response_format=rf)
            if c['stream']:
                res = srv.post_sse(req)
                content = res['content']; status = res['status']
                wq = {}
                # find welq json_valid in final usage chunk raw lines
                for line in res.get('raw_lines') or []:
                    try:
                        ob = json.loads(line[6:])
                        if ob.get('welq'): wq = ob['welq']
                    except Exception:
                        pass
                jok = bool(wq.get('json_valid', False))
            else:
                res = srv.post_nonstream(req)
                content = res['content']; status = res['status']; wq = res['welq']
                jok = bool(wq.get('json_valid', False))
            try:
                obj = json.loads(content)
                parsed = True
            except Exception as e:
                obj = None; parsed = False
            valid, _vo, verr = validate_json_response(content, rf)
            if rf['type'] == 'json_object':
                schema_ok = bool(parsed and isinstance(obj, (dict, list)))
                required_ok = schema_ok
            else:
                sch = rf['json_schema']['schema']
                schema_ok = bool(parsed and valid)
                required_ok = bool(parsed and schema_keys_ok(obj, sch))
            rec = dict(kind='json_case133', idx=i, mode=c['mode'], stream=bool(c['stream']),
                       status=status, content=content[:500], parsed=bool(parsed),
                       schema_ok=bool(schema_ok), required_keys_ok=bool(required_ok),
                       welq_json_valid=bool(jok), error=verr,
                       pass_all=bool(status == 200 and parsed and schema_ok and required_ok and jok))
            append(OUT, rec); rows.append(rec)
            print(f'[json133] {i} {c["mode"]} stream={c["stream"]} parsed={parsed} schema={schema_ok} '
                  f'req={required_ok} content={content[:100]!r}', flush=True)
        summary = dict(kind='json_summary133', n_cases=len(rows),
                       n_pass=int(sum(1 for r in rows if r['pass_all'])),
                       parsed=int(sum(1 for r in rows if r['parsed'])),
                       schema_ok=int(sum(1 for r in rows if r['schema_ok'])),
                       required_ok=int(sum(1 for r in rows if r['required_keys_ok'])),
                       pass_all=bool(len(rows) == 5 and all(r['pass_all'] for r in rows)))
        append(OUT, summary)
    finally:
        srv.stop()


if __name__ == '__main__':
    main()
