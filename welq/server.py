"""OpenAI-compatible HTTP server for the native WELQ Qwen4 engine (exp129 Step 3).

Endpoints:
  GET  /v1/models
  POST /v1/chat/completions  (stream=true SSE or non-streaming JSON)

Supports the official Qwen4 chat encoder (messages, tools, reasoning_effort),
temperature, top_p, top_k, presence_penalty, max_tokens, and optional native MTP
speculative decoding (--mtp --draft-k K).  Greedy requests use MTP+verify; sampled
requests use the exact B=1 decode path with the same sampling controls.
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import argparse, json, threading, time, uuid, math, sys
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
EOS = 248044
MODEL_ID = 'qwen4-35b-welq'


def _sample_from_logits(logits: torch.Tensor, temperature: float, top_p: float, top_k: int,
                        presence_penalty: float, seen: set[int]) -> int:
    x = logits.detach().float().clone()
    if presence_penalty and seen:
        idx = torch.tensor(sorted(seen), dtype=torch.long, device=x.device)
        x[idx] -= float(presence_penalty)
    if temperature <= 0:
        return int(torch.argmax(x).item())
    x = x / float(temperature)
    if top_k and top_k > 0:
        k = min(int(top_k), x.numel())
        vals, inds = torch.topk(x, k, dim=-1)
        filt = torch.full_like(x, float('-inf'))
        filt[inds] = vals
        x = filt
    if top_p and 0.0 < top_p < 1.0:
        vals, inds = torch.sort(x, descending=True)
        probs = torch.softmax(vals, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum > float(top_p)
        # keep at least the first token above threshold
        keep = torch.ones_like(mask)
        keep[1:] = ~mask[:-1]
        inds2 = inds[keep]
        x = torch.full_like(x, float('-inf'))
        x[inds2] = logits.detach().float()[inds2] / float(temperature)
        if presence_penalty and seen:
            idx = torch.tensor(sorted(seen), dtype=torch.long, device=x.device)
            x[idx] -= float(presence_penalty)
    probs = torch.softmax(x, dim=-1)
    tok = torch.multinomial(probs, 1)
    return int(tok.item())


class WELQServer:
    def __init__(self, args):
        from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
        from welq.cli import _load_tok
        from welq.eval.qwen4_chat import _load_encoder
        self.args = args
        self.model_dir = resolve_model_dir(Path(args.checkpoint), args.model_dir)
        self.tok = _load_tok(self.model_dir)
        self.enc, self.ignore = _load_encoder(self.tok)
        t0 = time.perf_counter()
        self.eng = Qwen4Engine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype,
                               verbose=False, model_dir=str(self.model_dir))
        self.eng.reset_state(); self.eng.capture_graph(); self.eng.reset_state()
        self.mtp = None
        self.session = None
        self.mtp_error = None
        if args.mtp:
            try:
                from welq.engine.qwen4_mtp import Qwen4MTP
                from welq.engine.qwen4_spec import Qwen4SpecSession
                mp = Path(args.mtp_path)
                if not mp.exists():
                    raise FileNotFoundError(f'MTP checkpoint not found: {mp}')
                self.mtp = Qwen4MTP(self.eng, mp, max_ctx=args.max_ctx, kv_mode=1, verbose=False)
                self.session = Qwen4SpecSession(self.eng, self.mtp, K=args.draft_k, verbose=False)
                self.session.prepare = True
            except Exception as e:
                self.mtp_error = f'{type(e).__name__}: {e}'
                self.mtp = None; self.session = None
        self.lock = threading.Lock()
        self.load_s = time.perf_counter() - t0
        print(f'[welq.server] ready {self.load_s:.2f}s ckpt={args.checkpoint} mtp={bool(self.mtp)} '
              f'draft_k={args.draft_k} mtp_error={self.mtp_error}', flush=True)

    def _encode_chat(self, req):
        messages = req.get('messages') or []
        tools = req.get('tools')
        effort = req.get('reasoning_effort', None)
        if effort is not None:
            effort = str(effort).lower()
            if effort == 'medium':
                effort = 'high'
            if effort not in ('xhigh', 'high', 'low', 'off'):
                effort = 'high'
        if not messages:
            raise ValueError('messages must be a non-empty list')
        segs = self.enc.encode(messages, tools, add_generation_prompt=True, reasoning_effort=effort)
        ids = self.enc.to_tokens(segs)
        if not ids:
            raise ValueError('rendered prompt has zero tokens')
        return ids

    def _gen_greedy_spec(self, ids, max_tokens):
        """Generator yielding (token_id, meta) using MTP speculative decode (greedy)."""
        sess = self.session
        with torch.no_grad():
            pending = sess.prefill(ids, chunk_size=self.args.chunk_size, sync=True)
            generated = []
            # pending is the first token to emit; run rounds until max_tokens
            if max_tokens <= 0:
                return
            # Emit tokens from verify rounds: each round returns committed tokens.
            # The first pending token is emitted in the first round's committed list.
            while len(generated) < max_tokens:
                emitted, rec = sess.step()
                for t in emitted:
                    if len(generated) >= max_tokens:
                        break
                    generated.append(int(t))
                    yield int(t), rec
                    if int(t) == EOS:
                        return

    def _gen_sampled_or_b1(self, ids, max_tokens, temperature, top_p, top_k, presence_penalty, use_mtp_greedy):
        with torch.no_grad():
            if use_mtp_greedy and self.session is not None:
                yield from self._gen_greedy_spec(ids, max_tokens)
                return
            eng = self.eng
            eng.reset_state()
            eng.prefill_chunked(ids, chunk_size=self.args.chunk_size)
            torch.cuda.synchronize()
            seen = set()
            emitted = 0
            t0 = time.perf_counter()
            cur = None
            while emitted < max_tokens:
                if cur is None:
                    # sample first token from current logits
                    tok = _sample_from_logits(eng.logits, temperature, top_p, top_k, presence_penalty, seen)
                else:
                    tok = cur
                emitted += 1
                seen.add(tok)
                yield tok, dict(token_index=emitted, elapsed_ms=round((time.perf_counter() - t0) * 1000, 3))
                if tok == EOS:
                    return
                if emitted >= max_tokens:
                    return
                eng.pre_step(int(tok)); eng.graph.replay(); torch.cuda.synchronize()
                if temperature <= 0:
                    cur = int(eng.get_argmax())
                else:
                    cur = None

    def generate(self, req):
        ids = self._encode_chat(req)
        if len(ids) > self.args.max_ctx:
            raise ValueError(f'prompt tokens {len(ids)} > max_ctx {self.args.max_ctx}')
        max_tokens = int(req.get('max_tokens') or req.get('max_completion_tokens') or self.args.default_max_tokens)
        max_tokens = max(1, min(max_tokens, self.args.max_tokens))
        temperature = req.get('temperature', 0.0)
        temperature = 0.0 if temperature is None else float(temperature)
        top_p = float(req.get('top_p', 1.0) if req.get('top_p') is not None else 1.0)
        top_k = int(req.get('top_k', 0) or 0)
        presence_penalty = float(req.get('presence_penalty', 0.0) or 0.0)
        stream = bool(req.get('stream', False))
        use_spec = bool(self.session is not None and temperature <= 0.0)
        return ids, max_tokens, stream, (temperature, top_p, top_k, presence_penalty, use_spec)

    def run(self):
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(self, fmt, *a):
                pass

            def _send_json(self, code, obj):
                body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.split('?')[0] in ('/v1/models', '/models'):
                    obj = dict(object='list', data=[dict(id=MODEL_ID, object='model', created=0,
                               owned_by='welq', root=MODEL_ID, parent=None)])
                    self._send_json(200, obj)
                elif self.path == '/health':
                    self._send_json(200, dict(status='ok', mtp=bool(server_self.mtp)))
                else:
                    self._send_json(404, dict(error=dict(message='not found', type='invalid_request_error')))

            def do_POST(self):
                if self.path.split('?')[0] not in ('/v1/chat/completions', '/chat/completions'):
                    self._send_json(404, dict(error=dict(message='not found', type='invalid_request_error')))
                    return
                try:
                    ln = int(self.headers.get('Content-Length', '0'))
                    raw = self.rfile.read(ln) if ln > 0 else b'{}'
                    req = json.loads(raw.decode('utf-8'))
                    t_start = time.perf_counter()
                    ids, max_tokens, stream, params = server_self.generate(req)
                    temperature, top_p, top_k, presence_penalty, use_spec = params
                    cid = 'chatcmpl-' + uuid.uuid4().hex[:24]
                    created = int(time.time())
                    model = str(req.get('model') or MODEL_ID)
                    with server_self.lock:
                        gen = server_self._gen_sampled_or_b1(ids, max_tokens, temperature, top_p, top_k,
                                                             presence_penalty, use_spec)
                        if not stream:
                            toks = []; first_t = None; meta_last = {}
                            for tok, meta in gen:
                                if first_t is None:
                                    first_t = time.perf_counter() - t_start
                                toks.append(int(tok)); meta_last = meta
                            text = server_self.tok.decode(toks, skip_special_tokens=True)
                            finish = 'stop' if (toks and toks[-1] == EOS) or len(toks) < max_tokens else 'length'
                            total_s = time.perf_counter() - t_start
                            resp = dict(id=cid, object='chat.completion', created=created, model=model,
                                        choices=[dict(index=0, message=dict(role='assistant', content=text),
                                                      finish_reason=finish)],
                                        usage=dict(prompt_tokens=len(ids), completion_tokens=len(toks),
                                                   total_tokens=len(ids) + len(toks)),
                                        welq=dict(ttft_s=round(first_t if first_t is not None else total_s, 6),
                                                  total_s=round(total_s, 6),
                                                  tok_s=round(len(toks) / max(total_s, 1e-9), 3),
                                                  mtp_spec=bool(use_spec)))
                            self._send_json(200, resp)
                            return
                        # streaming SSE
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.send_header('Cache-Control', 'no-cache')
                        self.send_header('Connection', 'keep-alive')
                        self.end_headers()
                        def send_chunk(delta, finish=None):
                            obj = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                       choices=[dict(index=0, delta=delta, finish_reason=finish)])
                            data = ('data: ' + json.dumps(obj, ensure_ascii=False) + '\n\n').encode('utf-8')
                            self.wfile.write(data); self.wfile.flush()
                        send_chunk(dict(role='assistant', content=''))
                        toks = []; first_t = None
                        for tok, meta in gen:
                            if first_t is None:
                                first_t = time.perf_counter() - t_start
                            t = int(tok); toks.append(t)
                            piece = server_self.tok.decode([t], skip_special_tokens=True)
                            if piece:
                                send_chunk(dict(content=piece))
                        finish = 'stop' if (toks and toks[-1] == EOS) or len(toks) < max_tokens else 'length'
                        send_chunk(dict(), finish=finish)
                        done = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                    choices=[], usage=dict(prompt_tokens=len(ids), completion_tokens=len(toks),
                                                           total_tokens=len(ids) + len(toks)),
                                    welq=dict(ttft_s=round(first_t if first_t is not None else 0.0, 6),
                                              total_s=round(time.perf_counter() - t_start, 6),
                                              tok_s=round(len(toks) / max(time.perf_counter() - t_start, 1e-9), 3),
                                              mtp_spec=bool(use_spec)))
                        self.wfile.write(('data: ' + json.dumps(done, ensure_ascii=False) + '\n\n').encode('utf-8'))
                        self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
                except Exception as e:
                    try:
                        self._send_json(400, dict(error=dict(message=f'{type(e).__name__}: {e}',
                                                             type='invalid_request_error')))
                    except Exception:
                        pass

        srv = ThreadingHTTPServer((self.args.host, self.args.port), Handler)
        print(f'[welq.server] listening http://{self.args.host}:{self.args.port}', flush=True)
        srv.serve_forever()


def main(argv=None):
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps()
    ap = argparse.ArgumentParser(prog='python -m welq.server', description='OpenAI-compatible WELQ Qwen4 server')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8'], default='bf16')
    ap.add_argument('--chunk-size', type=int, default=256)
    ap.add_argument('--mtp', action='store_true', help='Enable native MTP speculative decoding')
    ap.add_argument('--mtp-path', default=str(ROOT / 'exp_opt' / 'exp_opt129' / 'work' / 'mtp_welq.pt'))
    ap.add_argument('--draft-k', type=int, default=2, choices=[1, 2, 3])
    ap.add_argument('--default-max-tokens', type=int, default=512)
    ap.add_argument('--max-tokens', type=int, default=4096)
    args = ap.parse_args(argv)
    srv = WELQServer(args)
    srv.run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
