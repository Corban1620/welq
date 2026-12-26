"""OpenAI-compatible SSE server for NemoChonk-Nano-95B WELQ checkpoints (exp146).

Selected by welq.server.main when welq_config.json model_family == 'nemochonk'.
Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming + non-streaming).
"""
from __future__ import annotations

import json
import time
import threading
import uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import torch

from .nemochonk_cli import encode_chat, sample_tok, prompt_logits, load_tok


class NemoChonkServer:
    def __init__(self, args):
        from welq.engine.offload.config import config_from_args
        from welq.engine.nemochonk_engine import NemoChonkEngine
        self.args = args
        self.t0 = time.perf_counter()
        self.family = 'nemochonk'
        try:
            from welq.models.registry import load_family_tokenizer
            self.tok, self.tokdir = load_family_tokenizer(args.checkpoint,
                                                          getattr(args, 'model_dir', None))
        except Exception:
            self.tok = load_tok(getattr(args, 'model_dir', None) or args.checkpoint)
            self.tokdir = getattr(args, 'model_dir', None) or args.checkpoint
        oc = config_from_args(args)
        self.oc = oc
        self.eng = NemoChonkEngine(
            args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, verbose=False,
            offload=oc.mode, vram_budget_gb=oc.vram_budget_gb, ram_budget_gb=oc.ram_budget_gb,
            offload_cpu_threads=oc.cpu_threads, prefill_head_alias=oc.prefill_head_alias,
            engram_direct_io=oc.engram_direct_io, offload_experts=oc.experts_path,
            offload_admit_margin=oc.admit_margin, offload_policy=oc.policy,
            tokenizer_dir=getattr(args, 'model_dir', None) or None,
            lookup=bool(getattr(args, 'lookup', False)))
        self.eng.reset_state()
        self.eng.capture_graph()
        self.eng.reset_state()
        self.lock = threading.Lock()
        self.load_s = round(time.perf_counter() - self.t0, 2)
        self.model_id = 'nemochonk-nano-95b-welq'
        self.ready = True

    def _generator(self, temperature, seed):
        if not temperature or float(temperature) <= 0.0:
            return None
        g = torch.Generator(device=self.eng.dev)
        g.manual_seed(int(seed) if seed is not None else int(time.time() * 1000) % (2 ** 31))
        return g

    @torch.no_grad()
    def stream(self, ids, max_tokens, temperature=0.0, top_p=0.95, top_k=0, seed=None):
        if len(ids) > self.eng.max_ctx:
            raise ValueError(f'prompt {len(ids)} tokens > max_ctx {self.eng.max_ctx}')
        gen = self._generator(temperature, seed)
        logits = prompt_logits(self.eng, ids)
        if self.eng.lookup_engine is not None:
            self.eng.lookup_reset(ids)
        cur = sample_tok(logits, temperature, top_p, top_k, gen)
        eos = int(getattr(self.tok, 'eos_token_id', None) or 2)
        for i in range(int(max_tokens)):
            if cur == eos:
                return
            yield cur
            if i + 1 >= int(max_tokens):
                return
            if self.eng.lookup_engine is not None:
                self.eng.lookup_append([cur])
            self.eng.step(cur, use_graph=self.eng.captured)
            cur = sample_tok(self.eng.logits, temperature, top_p, top_k, gen)

    def health(self):
        st = self.eng.offload_stats()
        vram = self.eng.vram_gib()
        return dict(
            status='ok', model_family='nemochonk', family='nemochonk',
            checkpoint=str(self.args.checkpoint), model=self.model_id,
            kv_dtype=self.args.kv_dtype, max_ctx=int(self.args.max_ctx),
            offload_mode=self.eng.offload_mode,
            offload=st, adaptive_hit_pct=st.get('adaptive_hit_pct', 0.0),
            lookup_enabled=bool(self.eng.lookup_engine is not None),
            lookup_stats=self.eng.lookup_stats(),
            n_hits=st.get('n_hits', 0), n_misses=st.get('n_misses', 0),
            vram=vram, vram_gib=vram.get('alloc'), peak_vram_gib=vram.get('peak_reserved'),
            rss_gib=st.get('rss_gib'), load_s=self.load_s, ready=True)

    def run(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *a):
                pass

            def _send_json(self, code, obj):
                body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except Exception:
                    pass

            def do_GET(self):
                try:
                    path = self.path.split('?')[0]
                    if path == '/health':
                        self._send_json(200, server.health()); return
                    if path in ('/v1/models', '/models'):
                        self._send_json(200, dict(object='list', data=[dict(
                            id=server.model_id, object='model', created=int(time.time()),
                            owned_by='welq')])); return
                    self._send_json(404, dict(error=dict(message='not found')))
                except Exception as e:
                    try:
                        self._send_json(500, dict(error=dict(message=f'{type(e).__name__}: {e}')))
                    except Exception:
                        pass

            def do_POST(self):
                if self.path.split('?')[0] not in ('/v1/chat/completions', '/chat/completions'):
                    self._send_json(404, dict(error=dict(message='not found'))); return
                try:
                    n = int(self.headers.get('Content-Length', '0'))
                    req = json.loads(self.rfile.read(n).decode('utf-8') if n else '{}')
                    msgs = req.get('messages') or []
                    if not isinstance(msgs, list):
                        raise ValueError('messages must be a list')
                    ids = encode_chat(server.tok, msgs, add_generation_prompt=True)
                    stream = bool(req.get('stream', False))
                    max_tokens = int(req.get('max_tokens') or getattr(server.args, 'default_max_tokens', 512))
                    max_tokens = min(max_tokens, int(getattr(server.args, 'max_tokens', 4096)))
                    temperature = req.get('temperature', 0.0)
                    top_p = req.get('top_p', 0.95)
                    top_k = req.get('top_k', 0)
                    seed = req.get('seed')
                    cid = 'chatcmpl-' + uuid.uuid4().hex[:24]
                    created = int(time.time())
                    model = req.get('model') or server.model_id
                    if not stream:
                        with server.lock:
                            toks = list(server.stream(ids, max_tokens, temperature, top_p, top_k, seed))
                        text = server.tok.decode(toks, skip_special_tokens=True)
                        self._send_json(200, dict(
                            id=cid, object='chat.completion', created=created, model=model,
                            choices=[dict(index=0, message=dict(role='assistant', content=text),
                                           finish_reason='stop')],
                            usage=dict(prompt_tokens=len(ids), completion_tokens=len(toks),
                                       total_tokens=len(ids) + len(toks))))
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    first = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                 choices=[dict(index=0, delta=dict(role='assistant'), finish_reason=None)])
                    self.wfile.write(('data: ' + json.dumps(first, ensure_ascii=False) + '\n\n').encode('utf-8'))
                    self.wfile.flush()
                    nt = 0
                    with server.lock:
                        for tok in server.stream(ids, max_tokens, temperature, top_p, top_k, seed):
                            nt += 1
                            piece = server.tok.decode([tok], skip_special_tokens=True)
                            chunk = dict(id=cid, object='chat.completion.chunk', created=created,
                                         model=model, choices=[dict(index=0,
                                         delta=dict(content=piece), finish_reason=None)])
                            self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode('utf-8'))
                            self.wfile.flush()
                    usage_chunk = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                       choices=[], usage=dict(prompt_tokens=len(ids),
                                       completion_tokens=nt, total_tokens=len(ids) + nt))
                    self.wfile.write(('data: ' + json.dumps(usage_chunk, ensure_ascii=False) + '\n\n').encode('utf-8'))
                    self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as e:
                    try:
                        self._send_json(400, dict(error=dict(
                            message=f'{type(e).__name__}: {e}', type='invalid_request_error')))
                    except Exception:
                        pass

        srv = ThreadingHTTPServer((server.args.host, server.args.port), Handler)
        print(f'[welq.server:nemochonk] listening http://{server.args.host}:{server.args.port} '
              f'family={server.family}', flush=True)
        srv.serve_forever()


def run_nemochonk_server(args):
    s = NemoChonkServer(args)
    s.run()
    return 0
