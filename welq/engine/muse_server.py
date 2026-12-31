"""Lightweight OpenAI-compatible server for Muse-Glimmer WELQ checkpoints (exp138).

Selected automatically by welq.server.main when welq_config.json model_family ==
'muse_glimmer_dense'; the existing Qwen4 WELQServer path is untouched.
Supports /health, /v1/models, /v1/chat/completions (SSE streaming + non-streaming).
"""
from __future__ import annotations
import os, json, time, threading, traceback, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import torch

from .muse_cli import encode_chat, DATE


class MuseServer:
    def __init__(self, args):
        import welq.models.registry as reg
        from .muse_engine import MuseEngine
        self.args = args
        self.t0 = time.perf_counter()
        self.family = reg.detect_model_family(args.checkpoint)
        self.tok, self.tokdir = reg.load_family_tokenizer(args.checkpoint, getattr(args, 'model_dir', None))
        from .muse_spec import (normalize_spec_mode, resolve_spec_mode,
                                project_post_dflash_headroom_gib, SPEC_MODES)
        raw_spec = getattr(args, 'spec_mode', None)
        if raw_spec is None:
            if getattr(args, 'dflash2', False):
                raw_spec = 'dflash'
            elif getattr(args, 'lookup', False):
                raw_spec = 'lookup'
            else:
                raw_spec = 'auto'
        self.spec_mode_requested = normalize_spec_mode(raw_spec)
        self.spec_mode = self.spec_mode_requested
        self.lookup_enabled = self.spec_mode_requested in ('lookup', 'auto', 'dflash')
        want_dflash = self.spec_mode_requested in ('dflash', 'auto')
        mb = os.environ.get('WELQ_MUSE_MR_BUILD_DIR')
        self.eng = MuseEngine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, verbose=False,
                              embed_host=True, capture_taps=want_dflash, mr_build_dir=mb)
        self.raw_post_dflash_headroom_gib = round(project_post_dflash_headroom_gib(self.eng), 4)
        self.dflash2_error = None
        self.dflash = None; self.session = None
        apath = getattr(args, 'dflash2_path', None) or os.environ.get('WELQ_MUSE_ASSISTANT_PATH')
        try:
            resolved = resolve_spec_mode(self.eng, self.spec_mode_requested,
                                         dflash_factory=(apath if (apath and want_dflash) else None),
                                         projected=self.raw_post_dflash_headroom_gib)
        except Exception as e:
            self.dflash2_error = f'{type(e).__name__}: {e}'
            resolved = 'lookup' if self.spec_mode_requested == 'auto' else 'off'
        self.resolved_spec_mode = resolved
        self.spec_mode = resolved
        self.dflash2 = bool(resolved == 'dflash')
        if resolved == 'dflash':
            try:
                from .muse_dflash2 import MuseDFlash2, MuseDFlashSession
                if not apath:
                    raise FileNotFoundError('pass --dflash2-path or set WELQ_MUSE_ASSISTANT_PATH')
                self.dflash = MuseDFlash2(self.eng, assistant_path=apath, verbose=False)
                md = int(os.environ.get('WELQ_MUSE_MAX_DRAFT', '15') or 15)
                self.session = MuseDFlashSession(
                    self.eng, self.dflash, spec_mode='dflash',
                    dspark_thresh=getattr(args, 'dspark_thresh', None),
                    max_draft=min(15, max(1, md)), lookup=True)
            except Exception as e:
                self.dflash2_error = f'{type(e).__name__}: {e}'
                self.dflash2 = False; self.dflash = None; self.session = None
                self.resolved_spec_mode = 'lookup'; self.spec_mode = 'lookup'
        if self.session is None and self.resolved_spec_mode == 'lookup':
            try:
                from .muse_dflash2 import MuseDFlashSession
                self.session = MuseDFlashSession(self.eng, None, spec_mode='lookup',
                                                 max_draft=7, lookup=True)
            except Exception as e:
                self.dflash2_error = f'{type(e).__name__}: {e}'
                self.session = None
        if self.session is None:
            self.eng.reset_state(); self.eng.capture_graph(); self.eng.reset_state()
            self.eng.pre_step(200000); self.eng.graph.replay(); torch.cuda.synchronize(); self.eng.reset_state()
        else:
            torch.cuda.synchronize()
        self.lock = threading.Lock()
        self.load_s = round(time.perf_counter() - self.t0, 2)
        self.engram_offload = getattr(args, 'engram_offload', None)
        self.ready = True

    def sample(self, temperature, top_p, top_k, gen):
        if temperature is None or float(temperature) <= 0.0:
            return int(self.eng.logits.argmax().item())
        return self.eng.sample_next(temperature=temperature, top_p=top_p, top_k=top_k, generator=gen)

    @torch.no_grad()
    def stream(self, ids, max_tokens, temperature, top_p, top_k, seed=None):
        if len(ids) > self.eng.max_ctx:
            raise ValueError(f'prompt {len(ids)} tokens > max_ctx {self.eng.max_ctx}')
        gen = None
        if temperature and float(temperature) > 0.0:
            gen = torch.Generator(device=self.eng.dev)
            gen.manual_seed(int(seed) if seed is not None else int(time.time() * 1000) % (2 ** 31))
        if self.session is not None:
            self.session.prefill_cached(ids, sample=(temperature is not None and float(temperature) > 0),
                                        temperature=temperature, top_p=top_p, top_k=top_k, generator=gen)
            emitted_total = 0
            while emitted_total < int(max_tokens):
                em, _rec = self.session.step(temperature=temperature, top_p=top_p, top_k=top_k, generator=gen)
                for tok in em:
                    if emitted_total >= int(max_tokens):
                        break
                    if int(tok) in self.eng.cfg.eos_token_ids:
                        return
                    emitted_total += 1
                    yield int(tok)
            return
        self.eng.reset_state()
        logits_last, _ = self.eng.prefill_layer_major(ids, capture_taps=False)
        cur = int(logits_last.argmax().item())
        for i in range(int(max_tokens)):
            if cur in self.eng.cfg.eos_token_ids:
                break
            yield cur
            if i + 1 < int(max_tokens):
                self.eng.step(cur, use_graph=self.eng.captured)
                cur = self.sample(temperature, top_p, top_k, gen)

    def health(self):
        lk = self.session.lookup.stats() if (self.session is not None and
                                              getattr(self.session, 'lookup', None) is not None) else None
        try:
            from welq import __version__ as _ver
        except Exception:
            _ver = '1.0.0'
        return dict(status='ok', model_family=self.family, family=self.family, version=str(_ver),
                    checkpoint=str(self.args.checkpoint), kv_dtype=self.args.kv_dtype,
                    max_ctx=int(self.args.max_ctx), spec_mode=self.spec_mode,
                    requested_spec_mode=self.spec_mode_requested,
                    resolved_spec_mode=getattr(self, 'resolved_spec_mode', self.spec_mode),
                    raw_post_dflash_headroom_gib=getattr(self, 'raw_post_dflash_headroom_gib', None),
                    lookup_enabled=bool(lk is not None), lookup_stats=lk,
                    dflash2=self.dflash2, dflash_loaded=bool(self.dflash is not None),
                    dflash2_error=self.dflash2_error,
                    engram_offload=self.engram_offload, load_s=self.load_s,
                    ready=True, vram=self.eng.vram_gib())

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
                    if self.path.split('?')[0] == '/health':
                        self._send_json(200, server.health()); return
                    if self.path.split('?')[0] in ('/v1/models', '/models'):
                        self._send_json(200, dict(object='list', data=[dict(id='muse-glimmer-30b-welq',
                            object='model', created=int(time.time()), owned_by='welq')])); return
                    self._send_json(404, dict(error=dict(message='not found')))
                except Exception as e:
                    try: self._send_json(500, dict(error=dict(message=f'{type(e).__name__}: {e}')))
                    except Exception: pass

            def do_POST(self):
                if self.path.split('?')[0] not in ('/v1/chat/completions', '/chat/completions'):
                    self._send_json(404, dict(error=dict(message='not found'))); return
                try:
                    n = int(self.headers.get('Content-Length', '0'))
                    req = json.loads(self.rfile.read(n).decode('utf-8') if n else '{}')
                    msgs = req.get('messages') or []
                    if not isinstance(msgs, list):
                        raise ValueError('messages must be a list')
                    msgs = [dict(role=str(m.get('role', 'user')),
                                 content=m.get('content') if isinstance(m.get('content'), str) else str(m.get('content', '')))
                            for m in msgs if isinstance(m, dict)]
                    kw = {}
                    if req.get('reasoning_effort') in ('low', 'medium', 'high', 'xhigh'):
                        kw['reasoning_effort'] = req['reasoning_effort']
                    ids = encode_chat(server.tok, msgs, True, kw)
                    stream = bool(req.get('stream', False))
                    max_tokens = int(req.get('max_tokens') or getattr(server.args, 'default_max_tokens', 512))
                    max_tokens = min(max_tokens, int(getattr(server.args, 'max_tokens', 4096)))
                    temperature = req.get('temperature', 0.0)
                    top_p = req.get('top_p', 0.95)
                    top_k = req.get('top_k', 64)
                    seed = req.get('seed')
                    cid = 'chatcmpl-' + uuid.uuid4().hex[:24]
                    created = int(time.time())
                    model = req.get('model') or 'muse-glimmer-30b-welq'
                    if not stream:
                        with server.lock:
                            toks = list(server.stream(ids, max_tokens, temperature, top_p, top_k, seed))
                        text = server.tok.decode(toks, skip_special_tokens=True)
                        self._send_json(200, dict(id=cid, object='chat.completion', created=created,
                            model=model, choices=[dict(index=0, message=dict(role='assistant', content=text),
                            finish_reason='stop')], usage=dict(prompt_tokens=len(ids),
                            completion_tokens=len(toks), total_tokens=len(ids) + len(toks))))
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    nt = 0
                    with server.lock:
                        for tok in server.stream(ids, max_tokens, temperature, top_p, top_k, seed):
                            nt += 1
                            piece = server.tok.decode([tok], skip_special_tokens=True)
                            chunk = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                         choices=[dict(index=0, delta=dict(content=piece), finish_reason=None)])
                            self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode('utf-8'))
                            self.wfile.flush()
                    usage_chunk = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                       choices=[], usage=dict(prompt_tokens=len(ids), completion_tokens=nt,
                                                              total_tokens=len(ids) + nt))
                    self.wfile.write(('data: ' + json.dumps(usage_chunk, ensure_ascii=False) + '\n\n').encode('utf-8'))
                    self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as e:
                    try:
                        self._send_json(400, dict(error=dict(message=f'{type(e).__name__}: {e}',
                                                             type='invalid_request_error')))
                    except Exception:
                        pass

        srv = ThreadingHTTPServer((self.args.host, self.args.port), Handler)
        print(f'[welq.server:muse] listening http://{self.args.host}:{self.args.port} '
              f'family={self.family} version=1.0.0', flush=True)
        srv.serve_forever()


def run_muse_server(args):
    s = MuseServer(args)
    s.run()
    return 0
