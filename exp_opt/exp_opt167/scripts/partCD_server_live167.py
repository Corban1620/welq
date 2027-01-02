"""exp167 live loopback HTTP/SSE tests for grammar (Part D) and elastic vision (Part C)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'

import sys, json, time, argparse, base64, threading, urllib.request
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))

OUT = ROOT / 'exp_opt/exp_opt167/results/partCD_server_live167.jsonl'


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def http_json(port, path, payload=None, timeout=180):
    if payload is None:
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}')
    else:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                     headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode('utf-8')
        code = r.status
    return code, body, time.perf_counter() - t0


def http_sse(port, path, payload, timeout=300):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                 headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    t0 = time.perf_counter()
    content_parts = []; reasoning_parts = []; n_chunks = 0; code = None; usage = None
    ttft = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        code = r.status
        buf = b''
        while True:
            chunk = r.read(4096)
            if not chunk:
                break
            buf += chunk
            while b'\n\n' in buf:
                line, buf = buf.split(b'\n\n', 1)
                line = line.strip()
                if not line.startswith(b'data:'):
                    continue
                ds = line[5:].strip().decode('utf-8')
                if ds == '[DONE]':
                    continue
                try:
                    obj = json.loads(ds)
                except Exception:
                    continue
                if obj.get('usage'):
                    usage = obj['usage']
                for ch in obj.get('choices') or []:
                    d = ch.get('delta') or {}
                    if d.get('content'):
                        content_parts.append(d['content'])
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                    if d.get('reasoning_content'):
                        reasoning_parts.append(d['reasoning_content'])
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                n_chunks += 1
    dt = time.perf_counter() - t0
    return dict(code=code, content=''.join(content_parts), reasoning=''.join(reasoning_parts),
                chunks=n_chunks, usage=usage, wall_s=round(dt, 4), ttft_s=round(ttft or dt, 4))



def wait_health(port, timeout_s=60.0):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout_s:
        try:
            code, body, _ = http_json(port, '/health', timeout=10)
            if code == 200:
                return json.loads(body)
        except Exception as e:
            last = e
        time.sleep(0.5)
    raise RuntimeError(f'server on {port} never became healthy: {last}')

def make_server_args(ckpt, port, spec_mode='lookup', grammar=False, vision_weights=None, max_ctx=8192):
    from welq.engine.offload.config import add_offload_args
    ap = argparse.ArgumentParser()
    add_offload_args(ap)
    ns = ap.parse_args(['--offload', 'tiered', '--vram-budget-gb', '14.0', '--ram-budget-gb', '32.0'])
    ns.checkpoint = str(ckpt); ns.model_dir = None
    ns.host = '127.0.0.1'; ns.port = port
    ns.max_ctx = max_ctx; ns.kv_dtype = 'bf16'
    ns.default_max_tokens = 256; ns.max_tokens = 2048
    ns.lookup = (spec_mode == 'lookup'); ns.spec_mode = spec_mode
    ns.dflash_path = None
    ns.grammar = bool(grammar); ns.vision_weights = vision_weights
    return ns


def run_grammar_server():
    from welq.engine.nemochonk_server import NemoChonkServer
    ckpt = ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw'
    ns = make_server_args(ckpt, 18971, spec_mode='lookup', grammar=True)
    srv = NemoChonkServer(ns)
    t = threading.Thread(target=srv.run, daemon=True); t.start()
    wait_health(18971)
    schema = {
        'type': 'object',
        'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}, 'unit': {'enum': ['c', 'f'], 'type': 'string'}},
        'required': ['city', 'days', 'unit'], 'additionalProperties': False,
    }
    # non-stream json_schema T=0
    c1, b1, w1 = http_json(18971, '/v1/chat/completions', {
        'model': srv.model_id,
        'messages': [{'role': 'user', 'content': 'Give weather for Paris for 3 days in c as JSON.'}],
        'temperature': 0.0, 'max_tokens': 768, 'reasoning_effort': 'low',
        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'w', 'schema': schema}},
    })
    msg = json.loads(b1)['choices'][0]['message']
    ok1 = False
    try:
        obj = json.loads(msg.get('content') or '{}'); ok1 = isinstance(obj, dict) and obj.get('unit') in ('c', 'f') and isinstance(obj.get('days'), int)
    except Exception:
        ok1 = False
    append(dict(kind='partD_live_http167', test='json_schema_nonstream_t0', http_code=c1,
                content=msg.get('content'), reasoning_len=len(msg.get('reasoning_content') or ''),
                schema_ok=bool(ok1), pass_=bool(c1 == 200 and ok1)))
    # SSE stream json_object T=1.0
    sse = http_sse(18971, '/v1/chat/completions', {
        'model': srv.model_id,
        'messages': [{'role': 'user', 'content': 'Return a JSON object with a name and value field.'}],
        'temperature': 1.0, 'top_p': 0.95, 'max_tokens': 768, 'seed': 42,
        'reasoning_effort': 'low', 'stream': True,
        'response_format': {'type': 'json_object'},
    })
    ok2 = False
    try:
        ok2 = isinstance(json.loads(sse['content'].strip()), dict)
    except Exception:
        ok2 = False
    append(dict(kind='partD_live_http167', test='json_object_sse_t1', http_code=sse['code'],
                content_preview=sse['content'][:200], chunks=sse['chunks'],
                valid_json=bool(ok2), pass_=bool(sse['code'] == 200 and ok2)))
    print('[live grammar server] nonstream', ok1, 'sse', ok2, flush=True)


def run_vision_server():
    from welq.engine.nemochonk_server import NemoChonkServer
    from vision_ref167 import make_test_images, VDIR
    ckpt = ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw'
    wp = str(VDIR / 'nemochonk_vision_bf16.safetensors')
    ns = make_server_args(ckpt, 18972, spec_mode='lookup', grammar=False, vision_weights=wp)
    srv = NemoChonkServer(ns)
    t = threading.Thread(target=srv.run, daemon=True); t.start()
    wait_health(18972)

    def text_greedy_check():
        c, b, w = http_json(18972, '/v1/chat/completions', {
            'model': srv.model_id,
            'messages': [{'role': 'user', 'content': 'Name three primary colors and one French city briefly.'}],
            'temperature': 0.0, 'max_tokens': 48, 'spec_mode': 'lookup',
        })
        msg = json.loads(b)['choices'][0]['message']
        txt = (msg.get('content') or '') + '\n' + (msg.get('reasoning_content') or '')
        u = json.loads(b).get('usage') or {}
        return txt, w, u.get('completion_tokens'), c

    txt_before, wall_before, nt_before, code_b = text_greedy_check()
    health_b = json.loads(http_json(18972, '/health')[1])
    alloc_before = health_b['vram']['alloc']
    t1_bytes_before = (health_b.get('t1_t2_layout') or {}).get('bytes_t1')

    paths = make_test_images()
    b64 = base64.b64encode(Path(paths[0]).read_bytes()).decode('ascii')
    url = 'data:image/png;base64,' + b64
    sse = http_sse(18972, '/v1/chat/completions', {
        'model': srv.model_id,
        'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': url}},
            {'type': 'text', 'text': 'What text is shown in this image? Answer concisely after thinking.'},
        ]}],
        'temperature': 0.0, 'max_tokens': 256, 'stream': True,
    })
    health_a = json.loads(http_json(18972, '/health')[1])
    alloc_after = health_a['vram']['alloc']
    t1_bytes_after = (health_a.get('t1_t2_layout') or {}).get('bytes_t1')
    vision_last = ((health_a.get('vision') or {}).get('last_stats') or {})
    vision_idle_delta_mib = float(vision_last.get('idle_alloc_delta_mib', (alloc_after - alloc_before) * 1024.0))
    alloc_after_image_delta_mib = (alloc_after - alloc_before) * 1024.0

    txt_after, wall_after, nt_after, code_a = text_greedy_check()
    health_2 = json.loads(http_json(18972, '/health')[1])
    alloc_after_followup = health_2['vram']['alloc']
    followup_alloc_delta_mib = (alloc_after_followup - alloc_before) * 1024.0
    rec = dict(kind='partC_live_vision_sse167',
               mm_http=sse['code'], mm_chunks=sse['chunks'], mm_ttft_s=sse['ttft_s'], mm_wall_s=sse['wall_s'],
               mm_content=sse['content'][:300], mm_reasoning_preview=sse['reasoning'][:300],
               mm_nonempty=bool(sse['content'].strip() or sse['reasoning'].strip()),
               text_greedy_before_match_after=bool(txt_before == txt_after),
               t1_bytes_before=int(t1_bytes_before or 0), t1_bytes_after_vision=int(t1_bytes_after or 0),
               t1_bytes_after_followup=int((health_2.get('t1_t2_layout') or {}).get('bytes_t1') or 0),
               idle_vision_alloc_delta_mib=round(vision_idle_delta_mib, 4),
               alloc_after_image_delta_mib=round(alloc_after_image_delta_mib, 3),
               followup_alloc_delta_mib=round(followup_alloc_delta_mib, 3),
               vision_encode_wall_s=vision_last.get('encode_wall_s'),
               vision_peak_extra_after_drop_gib=vision_last.get('peak_extra_after_drop_gib'),
               peak_reserved_gib=float(health_2['peak_vram_gib'] or health_2['vram']['reserved']),
               vram_health_after=health_2['vram'],
               text_before_wall_s=round(wall_before, 3), text_after_wall_s=round(wall_after, 3))
    rec['pass_'] = bool(sse['code'] == 200 and rec['mm_nonempty'] and rec['text_greedy_before_match_after']
                        and abs(rec['idle_vision_alloc_delta_mib']) <= 1.0
                        and abs(rec['followup_alloc_delta_mib']) <= 8.0
                        and rec['peak_reserved_gib'] <= 14.800)
    append(rec)
    print('[live vision server]', json.dumps({k: v for k, v in rec.items() if k != 'vram_health_after'}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['grammar', 'vision'], required=True)
    a = ap.parse_args()
    if a.part == 'grammar':
        run_grammar_server()
    else:
        run_vision_server()


if __name__ == '__main__':
    main()
