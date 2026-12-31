"""Unified Cascade-3 (Nemotron-H) CLI + OpenAI-compatible SSE server for welq run/bench/serve."""
from __future__ import annotations
import os, json, time, re, uuid, argparse, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import torch

from welq.models.registry import detect_model_family
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.nemotron_prefill import prefill_forward
from welq.spec.policy import CASCADE3_POLICY, normalize_spec_mode, spec_health_fields


def _version():
    try:
        from welq import __version__
        return __version__
    except Exception:
        return '1.0.0'


def load_tok(ckpt):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(Path(ckpt) / 'tokenizer'), trust_remote_code=True)


def render_prompt(tok, messages, tools=None, enable_thinking=False):
    kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=bool(enable_thinking))
    if tools:
        kw['tools'] = tools
    return tok.apply_chat_template(messages, **kw)


def sample_tok(logits, temperature=0.0, top_p=0.95, top_k=0):
    if temperature <= 0:
        return int(logits.argmax().item())
    x = logits.float() / float(temperature)
    if top_k and top_k > 0:
        v, i = torch.topk(x, min(int(top_k), x.numel()))
        y = torch.full_like(x, float('-inf')); y[i] = v; x = y
    if top_p and 0 < top_p < 1:
        v, i = torch.sort(x, descending=True)
        pr = torch.softmax(v, -1); c = torch.cumsum(pr, -1)
        mask = c > float(top_p); keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
        y = torch.full_like(x, float('-inf')); y[i[keep]] = x[i[keep]]; x = y
    return int(torch.multinomial(torch.softmax(x, -1), 1).item())


def parse_think(text: str):
    r = ''
    m = re.match(r'^\s* thinking(.*?)</think>(.*)$', text, re.S)
    if m:
        r, text = m.group(1).strip(), m.group(2)
    else:
        text = text.replace(' thinking', '').replace('</think>', '')
    return r, text


def parse_tools(text: str):
    calls = []
    for m in re.finditer(r'<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>', text, re.S):
        name, body = m.group(1), m.group(2)
        args = {}
        for pm in re.finditer(r'<parameter=([^>\s]+)>(.*?)</parameter>', body, re.S):
            v = pm.group(2).strip()
            try:
                args[pm.group(1)] = json.loads(v)
            except Exception:
                args[pm.group(1)] = v
        calls.append({'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function',
                      'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}})
    content = re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.S)
    return content.strip(), calls


@torch.no_grad()
def _prompt_logits(eng, ids):
    """Short prompts (T<=48) use the native decode graph (131 tok/s); longer use BF16 prefill."""
    eng.reset_state()
    if len(ids) <= 48:
        for tid in ids:
            eng.step(int(tid), use_graph=True)
        return eng.logits
    logits, _h, _t = prefill_forward(eng, ids, write_state=True, return_logits=True)
    return logits


@torch.no_grad()
def generate_text(eng, tok, ids, max_tokens, temperature=0.0, top_p=0.95, top_k=0, graph=True,
                  stop_ids=(), session=None):
    # Greedy can use the shared lossless Lookup fast-verify session.
    if session is not None and temperature <= 0.0:
        session.prefill(ids)
        eos = int(getattr(tok, 'eos_token_id', 11) or 11)
        stop = set(stop_ids or ()) | {eos}
        out = []
        while len(out) < int(max_tokens):
            em, _rec = session.step_greedy()
            if not em:
                break
            for t in em:
                if int(t) in stop:
                    return out
                out.append(int(t))
                if len(out) >= int(max_tokens):
                    break
        return out
    logits = _prompt_logits(eng, ids)
    cur = sample_tok(logits, temperature, top_p, top_k)
    out = []
    for i in range(max_tokens):
        out.append(cur)
        if cur in stop_ids or i + 1 >= max_tokens:
            break
        eng.step(cur, use_graph=graph)
        cur = sample_tok(eng.logits, temperature, top_p, top_k)
    return out


def _extract_ckpt(argv):
    for i, a in enumerate(argv):
        if a == '--checkpoint' and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith('--checkpoint='):
            return a.split('=', 1)[1]
    return None


def _add_spec_args(ap, default='auto'):
    ap.add_argument('--spec-mode', choices=['auto', 'dflash', 'lookup', 'off'], default=default,
                    help='Universal spec_mode: auto|dflash|lookup|off (Cascade-3 dflash resolves lookup; no DFlash drafter)')
    ap.add_argument('--lookup', action='store_true', help='Legacy shorthand for --spec-mode lookup')


def _resolve_requested(a):
    if getattr(a, 'lookup', False) and getattr(a, 'spec_mode', None) in (None, 'auto'):
        return 'lookup'
    return normalize_spec_mode(getattr(a, 'spec_mode', 'auto') or 'off', CASCADE3_POLICY)


def _make_engine_session(a, oc):
    from welq.engine.nemotron_spec import NemotronLookupSession
    eng = NemotronEngine(a.checkpoint, max_ctx=a.max_ctx, verbose=True,
                         offload=oc.mode, vram_budget_gb=oc.vram_budget_gb,
                         ram_budget_gb=oc.ram_budget_gb, offload_cpu_threads=oc.cpu_threads,
                         offload_experts=oc.experts_path, offload_admit_margin=oc.admit_margin,
                         offload_policy=oc.policy, lookup=False)
    eng.capture_graph(); eng.reset_state()
    req = _resolve_requested(a)
    sess = NemotronLookupSession(eng, spec_mode=req)
    return eng, sess, req


def format_banner(eng, sess, req, version=None):
    tel = sess.telemetry()
    return (f"startup: family=nemotron_h version={version or _version()} "
            f"checkpoint={getattr(eng, 'ckpt', '')} "
            f"spec_mode={tel['requested_spec_mode']}->{tel['resolved_spec_mode']} "
            f"raw_post_dflash_headroom_gib={float(tel.get('raw_post_dflash_headroom_gib') or 0.0):.4f} "
            f"lookup_enabled={bool(tel.get('lookup_enabled'))} dflash_loaded=False")


def run_main(argv=None):
    ap = argparse.ArgumentParser(prog='welq run (nemotron_h)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--prompt', default='Hello')
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--enable-thinking', action='store_true')
    ap.add_argument('--bench', action='store_true')
    _add_spec_args(ap, default='auto')
    from welq.engine.offload.config import add_offload_args, config_from_args
    add_offload_args(ap)
    a = ap.parse_args(argv)
    tok = load_tok(a.checkpoint)
    msgs = [{'role': 'user', 'content': a.prompt}]
    text = render_prompt(tok, msgs, enable_thinking=a.enable_thinking)
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    oc = config_from_args(a)
    eng, sess, req = _make_engine_session(a, oc)
    print(format_banner(eng, sess, req), flush=True)
    t0 = time.perf_counter()
    out = generate_text(eng, tok, ids, a.max_tokens, a.temperature, a.top_p, a.top_k,
                        stop_ids={int(getattr(tok, 'eos_token_id', 11) or 11)}, session=sess)
    wall = time.perf_counter() - t0
    txt = tok.decode(out, skip_special_tokens=False)
    r, c = parse_think(txt)
    if r:
        print(r, end='', flush=True)
    print(c, flush=True)
    print(f'decode: {len(out) / max(wall, 1e-9):.1f} tok/s ({len(out)} tokens in {wall:.3f} s)')
    tel = sess.telemetry()
    print('spec: ' + json.dumps({k: tel[k] for k in (
        'requested_spec_mode', 'resolved_spec_mode', 'raw_post_dflash_headroom_gib',
        'lookup_enabled', 'dflash_loaded')}, sort_keys=True))
    if a.bench:
        t1 = time.perf_counter()
        out2 = generate_text(eng, tok, ids, a.max_tokens, 0.0, a.top_p, a.top_k, session=sess)
        w = time.perf_counter() - t1
        print(f'bench: decode wall {len(out2) / max(w, 1e-9):.2f} tok/s')
    return 0


def _server_handle(server_self, req, stream=False):
    messages = req.get('messages') or []
    max_tokens = int(req.get('max_tokens', 128))
    temperature = float(req.get('temperature', 0.0))
    top_p = float(req.get('top_p', 0.95)); top_k = int(req.get('top_k', 0))
    tools = req.get('tools')
    model_id = req.get('model', 'nemotron-cascade3-30b-welq')
    tok = server_self.tok
    text = render_prompt(tok, messages, tools=tools,
                         enable_thinking=bool(req.get('enable_thinking', False)))
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    eng = server_self.eng
    sess = getattr(server_self, 'session', None)
    eos = int(getattr(tok, 'eos_token_id', 11) or 11)
    out_ids = generate_text(eng, tok, ids, max_tokens, temperature, top_p, top_k,
                            stop_ids={eos}, session=sess)
    raw = tok.decode(out_ids, skip_special_tokens=False)
    cid = 'chatcmpl-' + uuid.uuid4().hex[:16]
    created = int(time.time())
    if not stream:
        reasoning, content = parse_think(raw)
        content, calls = parse_tools(content)
        msg = {'role': 'assistant', 'content': content}
        if reasoning:
            msg['reasoning_content'] = reasoning
        if calls:
            msg['tool_calls'] = calls
        finish = 'tool_calls' if calls else 'stop'
        return dict(id=cid, object='chat.completion', created=created, model=model_id,
                    choices=[{'index': 0, 'message': msg, 'finish_reason': finish}],
                    usage={'prompt_tokens': len(ids), 'completion_tokens': len(out_ids),
                           'total_tokens': len(ids) + len(out_ids)})
    chunks = []
    chunks.append(dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                       choices=[{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]))
    for tid in out_ids:
        piece = tok.decode([tid], skip_special_tokens=False)
        chunks.append(dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                           choices=[{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]))
    chunks.append(dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                       choices=[{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]))
    chunks.append(dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                       choices=[], usage={'prompt_tokens': len(ids),
                                          'completion_tokens': len(out_ids),
                                          'total_tokens': len(ids) + len(out_ids)}))
    return chunks


def serve_main(argv=None):
    ap = argparse.ArgumentParser(prog='welq serve (nemotron_h)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-ctx', type=int, default=8192)
    _add_spec_args(ap, default='auto')
    from welq.engine.offload.config import add_offload_args, config_from_args
    add_offload_args(ap)
    a = ap.parse_args(argv)
    tok = load_tok(a.checkpoint)
    oc = config_from_args(a)
    eng, sess, req = _make_engine_session(a, oc)
    print(format_banner(eng, sess, req), flush=True)
    srv_obj = type('Srv', (), {})()
    srv_obj.tok = tok; srv_obj.eng = eng; srv_obj.args = a; srv_obj.session = sess
    srv_obj.family = 'nemotron_h'; srv_obj.version = _version()

    def health_obj():
        tel = sess.telemetry()
        h = spec_health_fields(
            family='nemotron_h', version=_version(),
            requested_spec_mode=tel['requested_spec_mode'],
            resolved_spec_mode=tel['resolved_spec_mode'],
            raw_post_dflash_headroom_gib=tel['raw_post_dflash_headroom_gib'],
            lookup_enabled=tel['lookup_enabled'], dflash_loaded=False,
            lookup_stats=tel.get('lookup_stats'))
        h.update(status='ok', model='nemotron-cascade3-30b-welq', max_ctx=a.max_ctx,
                 vision_enabled=False, checkpoint=str(a.checkpoint),
                 lookup_enabled=bool(tel['lookup_enabled']))
        return h

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/health':
                self._json(200, health_obj())
            elif path in ('/v1/models', '/models'):
                self._json(200, {'object': 'list', 'data': [{'id': 'nemotron-cascade3-30b-welq',
                                                              'object': 'model',
                                                              'created': int(time.time()),
                                                              'owned_by': 'welq'}]})
            else:
                self._json(404, {'error': 'not found'})
        def do_POST(self):
            if self.path.split('?')[0] not in ('/v1/chat/completions', '/chat/completions'):
                return self._json(404, {'error': 'not found'})
            n = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(n).decode('utf-8'))
            stream = bool(req.get('stream', False))
            with server_lock:
                resp = _server_handle(srv_obj, req, stream=stream)
            if not stream:
                return self._json(200, resp)
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache'); self.end_headers()
            for c in resp:
                self.wfile.write(('data: ' + json.dumps(c, ensure_ascii=False) + '\n\n').encode('utf-8'))
                self.wfile.flush()
            self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
    server_lock = threading.Lock()
    print(f'[welq.server:nemotron_h] listening http://{a.host}:{a.port} family=nemotron_h version={_version()}', flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.serve_forever()
    return 0
