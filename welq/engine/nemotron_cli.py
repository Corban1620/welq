"""Minimal Nemotron-Cascade-3 CLI + OpenAI-compatible SSE server for welq run/serve."""
from __future__ import annotations
import os, sys, json, time, re, uuid, argparse, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import torch

from welq.models.registry import detect_model_family
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.nemotron_prefill import prefill_forward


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
    m = re.match(r'^\s*<think>(.*?)</think>(.*)$', text, re.S)
    if m:
        r, text = m.group(1).strip(), m.group(2)
    else:
        text = text.replace('<think>', '').replace('</think>', '')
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
                  stop_ids=()):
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


def run_main(argv=None):
    ap = argparse.ArgumentParser(prog='welq run')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--prompt', default='Hello')
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--enable-thinking', action='store_true')
    from welq.engine.offload.config import add_offload_args, config_from_args
    add_offload_args(ap)
    a = ap.parse_args(argv)
    tok = load_tok(a.checkpoint)
    msgs = [{'role': 'user', 'content': a.prompt}]
    text = render_prompt(tok, msgs, enable_thinking=a.enable_thinking)
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    oc = config_from_args(a)
    eng = NemotronEngine(a.checkpoint, max_ctx=a.max_ctx, verbose=True,
                         offload=oc.mode, vram_budget_gb=oc.vram_budget_gb,
                         ram_budget_gb=oc.ram_budget_gb, offload_cpu_threads=oc.cpu_threads,
                         offload_experts=oc.experts_path, offload_admit_margin=oc.admit_margin,
                         offload_policy=oc.policy, lookup=bool(getattr(a, 'lookup', False)))
    eng.capture_graph(); eng.reset_state()
    out = generate_text(eng, tok, ids, a.max_tokens, a.temperature, a.top_p, a.top_k,
                        stop_ids={int(getattr(tok, 'eos_token_id', 11) or 11)})
    txt = tok.decode(out, skip_special_tokens=False)
    r, c = parse_think(txt)
    if r:
        print(r, end='', flush=True)
    print(c, flush=True)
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
    logits = _prompt_logits(eng, ids)
    cur = sample_tok(logits, temperature, top_p, top_k)
    eos = int(getattr(tok, 'eos_token_id', 11) or 11)
    cid = 'chatcmpl-' + uuid.uuid4().hex[:16]
    created = int(time.time())
    out_ids = []
    if not stream:
        for i in range(max_tokens):
            if cur == eos:
                break
            out_ids.append(cur)
            if i + 1 >= max_tokens:
                break
            eng.step(cur, use_graph=True)
            cur = sample_tok(eng.logits, temperature, top_p, top_k)
        raw = tok.decode(out_ids, skip_special_tokens=False)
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
    for i in range(max_tokens):
        if cur == eos:
            break
        out_ids.append(cur)
        piece = tok.decode([cur], skip_special_tokens=False)
        chunks.append(dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                           choices=[{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]))
        if i + 1 >= max_tokens:
            break
        eng.step(cur, use_graph=True)
        cur = sample_tok(eng.logits, temperature, top_p, top_k)
    chunks.append(dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                       choices=[{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]))
    return chunks


def serve_main(argv=None):
    ap = argparse.ArgumentParser(prog='welq serve')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--lookup', action='store_true', help='Enable exp152 universal suffix lookup hooks')
    from welq.engine.offload.config import add_offload_args, config_from_args
    add_offload_args(ap)
    a = ap.parse_args(argv)
    tok = load_tok(a.checkpoint)
    oc = config_from_args(a)
    eng = NemotronEngine(a.checkpoint, max_ctx=a.max_ctx, verbose=True,
                         offload=oc.mode, vram_budget_gb=oc.vram_budget_gb,
                         ram_budget_gb=oc.ram_budget_gb, offload_cpu_threads=oc.cpu_threads,
                         offload_experts=oc.experts_path, offload_admit_margin=oc.admit_margin,
                         offload_policy=oc.policy, lookup=bool(getattr(a, 'lookup', False)))
    eng.capture_graph(); eng.reset_state()
    class Srv:
        pass
    srv_obj = Srv(); srv_obj.tok = tok; srv_obj.eng = eng; srv_obj.args = a
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.path.split('?')[0] in ('/health', '/v1/models'):
                self._json(200, {'status': 'ok', 'model': 'nemotron-cascade3-30b-welq',
                                 'max_ctx': a.max_ctx, 'vision_enabled': False,
                                 'lookup_enabled': bool(eng.lookup_engine is not None),
                                 'lookup_stats': eng.lookup_stats()})
            else:
                self._json(404, {'error': 'not found'})
        def do_POST(self):
            if self.path.split('?')[0] not in ('/v1/chat/completions', '/chat/completions'):
                return self._json(404, {'error': 'not found'})
            n = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(n).decode('utf-8'))
            stream = bool(req.get('stream', False))
            if not stream:
                return self._json(200, _server_handle(srv_obj, req, stream=False))
            resp = _server_handle(srv_obj, req, stream=True)
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache'); self.end_headers()
            for c in resp:
                self.wfile.write(('data: ' + json.dumps(c, ensure_ascii=False) + '\n\n').encode('utf-8'))
                self.wfile.flush()
            self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f'[welq.nemotron.server] listening http://{a.host}:{a.port}', flush=True)
    srv.serve_forever()
    return 0
