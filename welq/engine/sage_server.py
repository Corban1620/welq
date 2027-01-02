"""OpenAI-compatible SSE server for Sage-A1.5 WELQ checkpoints (exp168).

Supports canonical Sage chat/tool/Verification formatting, llguidance grammar
restrictions, multimodal image inputs through the elastic zero-idle-VRAM Qwen3-VL
vision tower, and lossless spec decoding (auto|mtp|lookup|off).
"""
from __future__ import annotations
import os, sys, json, time, threading, traceback, uuid, argparse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import torch

from welq.chat.sage_a15 import (load_sage_tokenizer, render_sage_text,
                                encode_sage_conversation, SageA15OutputParser)
from welq.engine.sage_engine import SageEngine
from welq.engine.sage_spec import SageSpecSession


def _version():
    try:
        from welq import __version__
        return __version__
    except Exception:
        return '1.0.0'


def _welq_config(ckpt):
    p = Path(ckpt) / 'welq_config.json'
    if p.exists():
        return json.loads(p.read_text())
    return {}


class SageServer:
    def __init__(self, args):
        self.args = args
        self.ckpt = Path(args.checkpoint)
        self.tok = load_sage_tokenizer(self.ckpt)
        kv_dtype = getattr(args, 'kv_dtype', 'fp32')
        self.eng = SageEngine(str(self.ckpt), max_ctx=int(getattr(args, 'max_ctx', 8192)),
                              kv_dtype=kv_dtype, verbose=False,
                              vision_path=(getattr(args, 'vision_path', None) or
                                           str(self.ckpt / 'vision.safetensors')),
                              load_mtp=True)
        from welq.spec.policy import normalize_spec_mode, resolve_sage_spec_mode, SAGE_POLICY
        raw_req = getattr(args, 'spec_mode', None)
        if raw_req is None:
            raw_req = 'mtp' if getattr(args, 'mtp', False) else (
                'lookup' if getattr(args, 'lookup', False) else 'auto')
        self.requested_spec = normalize_spec_mode(raw_req, SAGE_POLICY)
        self.resolved_spec, self.lookup_enabled = resolve_sage_spec_mode(self.eng, self.requested_spec)
        self.grammar_flag = bool(getattr(args, 'grammar', False))
        self.draft_k = int(getattr(args, 'draft_k', 4) or 4)
        if getattr(args, 'mtp_kmax', None):
            self.draft_k = min(self.draft_k, int(args.mtp_kmax)) if int(args.mtp_kmax) >= 2 else 4
        self.vision_arg = bool(getattr(args, 'vision', False))
        self.vision_path = Path(getattr(args, 'vision_path', None) or (self.ckpt / 'vision.safetensors'))
        self.vision_auto = bool(self.vision_path.exists())
        self.vision = None
        self.vision_proc = None
        self.default_enable_thinking = bool(getattr(args, 'enable_thinking', True))
        self.default_max_tokens = int(getattr(args, 'default_max_tokens', 256) or 256)
        self.model_id = self.ckpt.name
        self.lock = threading.Lock()
        self.t0 = time.perf_counter()
        # prewarm text graph without allocating vision weights
        self.eng.capture_graph()
        self.eng.reset_state()
        self.load_s = round(time.perf_counter() - self.t0, 2)
        reserved = torch.cuda.memory_reserved() / 2**30
        self.raw_headroom = round(max(0.0, 14.80 - reserved - 64.0 / 1024.0), 4)

    # ---------------- vision ----------------
    def _ensure_vision(self):
        if self.vision is None:
            if not (self.vision_arg or self.vision_auto):
                raise ValueError('vision is not enabled (pass --vision)')
            if not self.vision_path.exists():
                raise ValueError(f'vision weights not found: {self.vision_path}')
            self.vision = self.eng.load_vision(str(self.vision_path))
            from welq.engine.sage_vision import load_sage_processor
            self.vision_proc = load_sage_processor(self.ckpt)
        return self.vision, self.vision_proc

    def _vision_enabled(self):
        return bool(self.vision_arg or self.vision_auto)

    # ---------------- request preparation ----------------
    @torch.no_grad()
    def prepare(self, req):
        messages = req.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages must be a non-empty list')
        tools = req.get('tools')
        if tools is not None and not isinstance(tools, list):
            raise ValueError('tools must be a list')
        ctk = req.get('chat_template_kwargs') or {}
        if not isinstance(ctk, dict):
            raise ValueError('chat_template_kwargs must be an object')
        verification = bool(ctk.get('verification', req.get('verification', False)))
        if 'enable_thinking' in req and req.get('enable_thinking') is not None:
            enable_thinking = bool(req.get('enable_thinking'))
        elif req.get('response_format') is not None:
            enable_thinking = False
        else:
            enable_thinking = bool(self.default_enable_thinking)
        from welq.spec.grammar import grammar_from_request
        gmode = 'think' if enable_thinking else 'active'
        gspec = grammar_from_request(req, grammar_flag=self.grammar_flag, initial_mode=gmode)
        from welq.engine.sage_vision import extract_images, processor_expand, compute_mrope_positions
        images = extract_images(messages)
        if images:
            if not self._vision_enabled():
                raise ValueError('image input requires --vision')
            vm, proc = self._ensure_vision()
            text = render_sage_text(self.tok, messages, add_generation_prompt=True,
                                    tools=tools, enable_thinking=enable_thinking,
                                    verification=verification)
            base_ids = [int(x) for x in self.tok(text, add_special_tokens=False)['input_ids']]
            exp = processor_expand(proc, base_ids, images, text=text)
            ids = exp['ids']; mm = exp['mm_token_type_ids']
            if mm is None:
                raise ValueError('processor did not return mm_token_type_ids')
            feats = vm.encode_features(exp['pixel_values'], exp['image_grid_thw'])
            pos_ids, rope_delta = compute_mrope_positions(
                ids, mm, exp['image_grid_thw'], spatial_merge_size=2)
            self.eng.set_multimodal_rope(pos_ids.to(self.eng.device), rope_delta)
            embeds = self.eng.build_multimodal_embeds(ids, feats)
            return dict(ids=ids, embeds=embeds, grammar_spec=gspec,
                        enable_thinking=enable_thinking, images=len(images))
        enc = encode_sage_conversation(self.tok, messages, tools=tools,
                                       enable_thinking=enable_thinking,
                                       verification=verification,
                                       add_generation_prompt=True)
        return dict(ids=[int(x) for x in enc['input_ids']], embeds=None, grammar_spec=gspec,
                    enable_thinking=enable_thinking, images=0)

    def _new_session(self, grammar_spec, seed=1234, enable_thinking=True):
        req = self.requested_spec
        if req == 'auto':
            mode = 'auto'
        elif req == 'mtp':
            mode = 'mtp' if self.eng.mtp is not None else 'lookup'
        elif req == 'lookup':
            mode = 'lookup'
        else:
            mode = 'off'
        sess = SageSpecSession(self.eng, mode=mode, K=min(max(2, self.draft_k), 8),
                               max_k=8, verbose=False, seed=int(seed))
        if grammar_spec is not None:
            sess.set_grammar(grammar_spec, tokenizer=self.tok,
                             initial_mode=('think' if enable_thinking else 'active'))
        return sess

    def _prefill_session(self, sess, prep, chunk_size=8):
        if prep['embeds'] is not None:
            sess.prefill_embeds(prep['ids'], prep['embeds'], chunk_size=chunk_size)
        else:
            sess.prefill(prep['ids'], chunk_size=chunk_size)

    # ---------------- generation ----------------
    @torch.no_grad()
    def generate(self, req):
        prep = self.prepare(req)
        ids = prep['ids']
        max_ctx = int(self.eng.max_ctx)
        if len(ids) > max_ctx:
            raise ValueError(f'prompt {len(ids)} tokens > max_ctx {max_ctx}')
        max_tokens = int(req.get('max_tokens', self.default_max_tokens) or self.default_max_tokens)
        max_tokens = max(1, min(max_tokens, 4096))
        temperature = float(req.get('temperature', 0.0) or 0.0)
        top_p = float(req.get('top_p', 0.95) if req.get('top_p') is not None else 0.95)
        top_k = int(req.get('top_k', 0) or 0)
        min_p = float(req.get('min_p', 0.0) or 0.0)
        seed = req.get('seed')
        seed = int(seed) if seed is not None else 1234
        sess = self._new_session(prep['grammar_spec'], seed=seed, enable_thinking=prep['enable_thinking'])
        self._prefill_session(sess, prep)
        stop_ids = {248044, 248046}
        out_ids = []
        sampled = temperature > 0.0
        while len(out_ids) < max_tokens:
            if sampled:
                em, rec = sess.step_sampled(temperature=temperature, top_p=top_p, top_k=top_k,
                                            min_p=min_p)
            else:
                em, rec = sess.step()
            if not em:
                break
            for t in em:
                t = int(t)
                if t in stop_ids:
                    return prep, out_ids, sess
                out_ids.append(t)
                if len(out_ids) >= max_tokens:
                    return prep, out_ids, sess
        return prep, out_ids, sess

    def _chat_chunks(self, cid, created, model_id, delta, finish_reason=None):
        return dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                    choices=[dict(index=0, delta=delta, finish_reason=finish_reason)])

    @torch.no_grad()
    def stream_events(self, req):
        prep = self.prepare(req)
        ids = prep['ids']
        if len(ids) > int(self.eng.max_ctx):
            raise ValueError(f'prompt {len(ids)} tokens > max_ctx {self.eng.max_ctx}')
        max_tokens = int(req.get('max_tokens', self.default_max_tokens) or self.default_max_tokens)
        max_tokens = max(1, min(max_tokens, 4096))
        temperature = float(req.get('temperature', 0.0) or 0.0)
        top_p = float(req.get('top_p', 0.95) if req.get('top_p') is not None else 0.95)
        top_k = int(req.get('top_k', 0) or 0)
        min_p = float(req.get('min_p', 0.0) or 0.0)
        seed = req.get('seed'); seed = int(seed) if seed is not None else 1234
        sess = self._new_session(prep['grammar_spec'], seed=seed, enable_thinking=prep['enable_thinking'])
        self._prefill_session(sess, prep)
        cid = 'chatcmpl-' + uuid.uuid4().hex[:16]
        created = int(time.time())
        model_id = req.get('model') or self.model_id
        parser = SageA15OutputParser(start_in_think=bool(prep['enable_thinking']))
        yield self._chat_chunks(cid, created, model_id, {'role': 'assistant'})
        out_ids = []
        stop_ids = {248044, 248046}
        sampled = temperature > 0.0
        finished = False
        while len(out_ids) < max_tokens and not finished:
            if sampled:
                em, rec = sess.step_sampled(temperature=temperature, top_p=top_p, top_k=top_k,
                                            min_p=min_p)
            else:
                em, rec = sess.step()
            if not em:
                break
            for t in em:
                t = int(t)
                if t in stop_ids:
                    finished = True; break
                out_ids.append(t)
                piece = self.tok.decode([t], skip_special_tokens=False)
                for d in parser.feed(piece):
                    yield self._chat_chunks(cid, created, model_id, d)
                if len(out_ids) >= max_tokens:
                    finished = True; break
        tail, fin = parser.finish()
        for d in tail:
            yield self._chat_chunks(cid, created, model_id, d)
        yield self._chat_chunks(cid, created, model_id, {}, fin)
        yield dict(id=cid, object='chat.completion.chunk', created=created, model=model_id,
                   choices=[], usage={'prompt_tokens': len(ids), 'completion_tokens': len(out_ids),
                                      'total_tokens': len(ids) + len(out_ids)})

    @torch.no_grad()
    def chat(self, req):
        prep, out_ids, sess = self.generate(req)
        raw = self.tok.decode(out_ids, skip_special_tokens=False)
        parser = SageA15OutputParser(start_in_think=bool(prep['enable_thinking']))
        parser.feed(raw)
        _, fin = parser.finish()
        res = parser.result
        msg = {'role': 'assistant', 'content': res['content']}
        if res['reasoning_content']:
            msg['reasoning_content'] = res['reasoning_content']
        if res['tool_calls']:
            msg['tool_calls'] = res['tool_calls']
        cid = 'chatcmpl-' + uuid.uuid4().hex[:16]
        return dict(id=cid, object='chat.completion', created=int(time.time()),
                    model=req.get('model') or self.model_id,
                    choices=[dict(index=0, message=msg,
                                  finish_reason=('tool_calls' if res['tool_calls'] else fin))],
                    usage={'prompt_tokens': len(prep['ids']), 'completion_tokens': len(out_ids),
                           'total_tokens': len(prep['ids']) + len(out_ids)})


def _add_args(ap):
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--kv-dtype', choices=['fp32', 'int4'], default='int4')
    ap.add_argument('--spec-mode', choices=['auto', 'mtp', 'lookup', 'off'], default='auto')
    ap.add_argument('--mtp', action='store_true')
    ap.add_argument('--lookup', action='store_true')
    ap.add_argument('--draft-k', type=int, default=4)
    ap.add_argument('--mtp-kmax', type=int, default=None)
    ap.add_argument('--chunk-size', '--prefill-chunk', dest='chunk_size', type=int, default=8)
    ap.add_argument('--vision', action='store_true')
    ap.add_argument('--vision-path', default=None)
    ap.add_argument('--grammar', action='store_true')
    ap.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--default-max-tokens', type=int, default=256)
    ap.add_argument('--max-tokens', type=int, default=4096)


def sage_serve_main(argv=None):
    ap = argparse.ArgumentParser(prog='welq serve (sage_a15)')
    _add_args(ap)
    a, unknown = ap.parse_known_args(argv)
    srv_obj = SageServer(a)
    from welq.spec.policy import spec_health_fields
    def health_obj():
        return spec_health_fields(
            family='sage_a15', version=_version(),
            requested_spec_mode=srv_obj.requested_spec,
            resolved_spec_mode=srv_obj.resolved_spec,
            raw_post_dflash_headroom_gib=srv_obj.raw_headroom,
            lookup_enabled=srv_obj.lookup_enabled,
            dflash_loaded=False,
            lookup_stats=(srv_obj.requested_spec in ('auto', 'lookup')))
    print(f'startup: family=sage_a15 version={_version()} checkpoint={a.checkpoint} '
          f'spec_mode={srv_obj.requested_spec}->{srv_obj.resolved_spec} '
          f'lookup_enabled={srv_obj.lookup_enabled} dflash_loaded=False '
          f'raw_post_dflash_headroom_gib={srv_obj.raw_headroom:.4f} '
          f'vision_enabled={srv_obj._vision_enabled()}', flush=True)

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *args):
            pass
        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/health':
                self._json(200, health_obj())
            elif path in ('/v1/models', '/models'):
                self._json(200, {'object': 'list', 'data': [{
                    'id': srv_obj.model_id, 'object': 'model',
                    'created': int(time.time()), 'owned_by': 'welq'}]})
            else:
                self._json(404, {'error': 'not found'})
        def do_POST(self):
            if self.path.split('?')[0] not in ('/v1/chat/completions', '/chat/completions'):
                return self._json(404, {'error': 'not found'})
            try:
                n = int(self.headers.get('Content-Length', 0))
                req = json.loads(self.rfile.read(n).decode('utf-8'))
                stream = bool(req.get('stream', False))
                with srv_obj.lock:
                    if not stream:
                        resp = srv_obj.chat(req)
                        return self._json(200, resp)
                    gen = srv_obj.stream_events(req)
                    first = next(gen)
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Transfer-Encoding', 'chunked')
                    self.end_headers()
                    def send_obj(o):
                        payload = ('data: ' + json.dumps(o, ensure_ascii=False) + '\n\n').encode('utf-8')
                        self.wfile.write(('%x\r\n' % len(payload)).encode() + payload + b'\r\n')
                        self.wfile.flush()
                    send_obj(first)
                    for c in gen:
                        send_obj(c)
                    end = b'data: [DONE]\n\n'
                    self.wfile.write(('%x\r\n' % len(end)).encode() + end + b'\r\n')
                    self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
                    return
            except ValueError as e:
                return self._json(400, {'error': {'message': str(e), 'type': 'invalid_request_error'}})
            except Exception as e:
                traceback.print_exc()
                return self._json(500, {'error': {'message': f'{type(e).__name__}: {e}', 'type': 'server_error'}})

    print(f'[welq.server:sage_a15] listening http://{a.host}:{a.port} family=sage_a15 '
          f'version={_version()}', flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.serve_forever()
    return 0
