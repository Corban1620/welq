"""OpenAI-compatible SSE server for NemoChonk-Nano-95B WELQ checkpoints.

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming + non-streaming).
Canonical Mistral-v15 request formatting/parsing lives in ``welq.chat.nemochonk_v15``
and is shared with the eval/calibration path.
"""
from __future__ import annotations

import json
import os
import time
import threading
import uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import torch

from .nemochonk_cli import (sample_tok, prompt_logits, load_tok,
                           runtime_info, format_runtime_banner)
from welq.chat.nemochonk_v15 import (
    encode_chat, validate_reasoning_effort, NemoChonkOutputParser,
)


def default_dflash_dir():
    env = (os.environ.get('WELQ_NEMO_DFLASH_PATH')
           or os.environ.get('WELQ_DFLASH153') or '')
    if env:
        return Path(env)
    root = Path(__file__).resolve().parents[2]
    cand = root / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
    return cand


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
        _req_spec = getattr(args, 'spec_mode', None)
        if _req_spec is None:
            _req_spec = 'lookup' if getattr(args, 'lookup', False) else 'off'
        if str(_req_spec or 'off').lower() != 'off':
            from .nemochonk_dflash_spec import install_spec_runtime_defaults
            install_spec_runtime_defaults(os.environ, _req_spec)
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
        self.model_id = 'nemochonk-nano-95b-welq'
        self.spec_mode = 'off'
        self.requested_spec_mode = None
        self.resolved_spec_mode = 'off'
        self.raw_post_dflash_headroom_gib = None
        self.sess = None
        self.grammar_flag = bool(getattr(args, 'grammar', False))
        self.vision_weights = getattr(args, 'vision_weights', None) or os.environ.get('WELQ_NEMO_VISION_WEIGHTS')
        self.vision_manager = None
        self._vision_prep = None
        self._init_spec_session()
        self.load_s = round(time.perf_counter() - self.t0, 2)
        self.runtime_info = runtime_info(self.eng, self.sess, self.requested_spec_mode)
        self.runtime_banner = format_runtime_banner(self.runtime_info)
        print(self.runtime_banner, flush=True)
        self.ready = True

    def _init_spec_session(self):
        requested = getattr(self.args, 'spec_mode', None)
        if requested is None:
            requested = 'lookup' if getattr(self.args, 'lookup', False) else 'off'
        requested = str(requested or 'off').lower()
        self.requested_spec_mode = requested
        self.resolved_spec_mode = requested
        if requested == 'off':
            self.spec_mode = 'off'
            return
        try:
            from .nemochonk_dflash_spec import NemoChonkDFlashSession
            from .dflash2_nemochonk import NemoChonkDFlash2
            path = Path(getattr(self.args, 'dflash_path', None) or default_dflash_dir())
            factory = None
            if requested in ('dflash', 'auto') and path.exists():
                factory = lambda: NemoChonkDFlash2(self.eng, str(path), verbose=False)
            self.sess = NemoChonkDFlashSession(
                self.eng, None, max_draft=7, lookup=True, verbose=False,
                dflash_factory=factory, spec_mode=requested)
            tel = self.sess.spec_telemetry()
            self.spec_mode = tel['resolved_spec_mode']
            self.resolved_spec_mode = tel['resolved_spec_mode']
            self.requested_spec_mode = tel['requested_spec_mode']
            self.raw_post_dflash_headroom_gib = tel['raw_post_dflash_headroom_gib']
            self.runtime_spec = tel
        except Exception as e:
            # Never break basic serving on an unavailable optional drafter.
            self.sess = None
            self.spec_mode = 'off'
            self.resolved_spec_mode = 'off'
            self._spec_error = f'{type(e).__name__}: {e}'

    def _generator(self, temperature, seed):
        if not temperature or float(temperature) <= 0.0:
            return None
        g = torch.Generator(device=self.eng.dev)
        g.manual_seed(int(seed) if seed is not None else int(time.time() * 1000) % (2 ** 31))
        return g

    @torch.no_grad()
    def _stream_spec(self, ids, max_tokens, temperature=0.0, top_p=0.95, top_k=0, seed=None):
        sess = self.sess
        sess.reset_state()
        gen = self._generator(temperature, seed)
        eos = int(getattr(self.tok, 'eos_token_id', None) or 2)
        sampled = bool(temperature and float(temperature) > 0.0)
        if sampled:
            sess.prefill_cached(ids, sample=True, temperature=temperature, top_p=top_p,
                                top_k=top_k, min_p=0.0, generator=gen)
        else:
            sess.prefill_cached(ids, sample=False)
        emitted = 0
        while emitted < int(max_tokens):
            if sampled:
                em, _rec = sess.step_sampled(
                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=0.0,
                    generator=gen, max_new=int(max_tokens) - emitted)
            else:
                em, _rec = sess.step_greedy()
            if not em:
                return
            for tok in em:
                if int(tok) == eos:
                    return
                yield int(tok)
                emitted += 1
                if emitted >= int(max_tokens):
                    return

    def _get_vision(self):
        if self.vision_weights is None:
            raise ValueError('multimodal image input requires --vision-weights (or WELQ_NEMO_VISION_WEIGHTS)')
        if self.vision_manager is None:
            from welq.engine.vision_elastic import ElasticVisionManager, NemoVisionPreprocessor
            wp = Path(self.vision_weights)
            self.vision_manager = ElasticVisionManager(weights_path=str(wp), config_dir=str(wp.parent))
            self._vision_prep = NemoVisionPreprocessor(str(wp.parent), self.tok)
        return self.vision_manager, self._vision_prep

    def _prepare_request(self, req):
        from welq.spec.grammar import grammar_from_request
        grammar_spec = grammar_from_request(req, grammar_flag=self.grammar_flag, initial_mode='think')
        msgs = req.get('messages') or []
        from welq.chat.nemochonk_v15 import messages_have_images, image_sources_from_messages, render_multimodal_text
        if messages_have_images(msgs):
            from welq.engine.vision_elastic import load_image_from_url
            effort = req.get('reasoning_effort')
            if effort is None and isinstance(req.get('chat_template_kwargs'), dict):
                effort = req['chat_template_kwargs'].get('reasoning_effort')
            effort = validate_reasoning_effort(effort)
            tools = req.get('tools')
            if tools is not None and not isinstance(tools, list):
                raise ValueError('tools must be a list of OpenAI tool definitions')
            rendered = render_multimodal_text(self.tok, msgs, reasoning_effort=effort, tools=tools)
            images = [u if not isinstance(u, str) else load_image_from_url(u)
                      for u in image_sources_from_messages(msgs)]
            vm, vp = self._get_vision()
            prep = vp.prepare(rendered, images)
            ids = [int(x) for x in prep['input_ids']]
            emb = vm.encode(prep['pixel_values'], prep['image_sizes'], engine=self.eng)
            return ids, emb, grammar_spec
        return self._encode_request(self, req), None, grammar_spec

    @torch.no_grad()
    def stream(self, ids, max_tokens, temperature=0.0, top_p=0.95, top_k=0, seed=None,
               image_embeds=None, grammar_spec=None):
        if len(ids) > self.eng.max_ctx:
            raise ValueError(f'prompt {len(ids)} tokens > max_ctx {self.eng.max_ctx}')
        from welq.spec.grammar import GrammarSession
        gs = None
        if grammar_spec is not None:
            gs = GrammarSession(grammar_spec, tokenizer=self.tok, initial_mode='think')
        if self.sess is not None and image_embeds is None:
            prev_gs = getattr(self.sess, 'grammar_session', None)
            self.sess.grammar_session = gs
            try:
                yield from self._stream_spec(ids, max_tokens, temperature, top_p, top_k, seed)
            finally:
                self.sess.grammar_session = prev_gs
            return
        gen = self._generator(temperature, seed)
        if image_embeds is not None:
            logits, _ = self.eng.prefill_layer_major(
                ids, capture_taps=False, image_embeds=image_embeds.to(self.eng.dev),
                image_token_id=int(getattr(getattr(self.eng, 'cfg', None), 'image_token_id', 10) or 10))
        else:
            logits = prompt_logits(self.eng, ids)
        if gs is not None:
            gs.apply_mask(logits, inplace=True)
        if self.eng.lookup_engine is not None:
            self.eng.lookup_reset(ids)
        cur = sample_tok(logits, temperature, top_p, top_k, gen)
        if gs is not None:
            gs.commit_tokens([int(cur)])
        eos = int(getattr(self.tok, 'eos_token_id', None) or 2)
        for i in range(int(max_tokens)):
            if cur == eos or (gs is not None and gs.error()):
                return
            yield cur
            if i + 1 >= int(max_tokens):
                return
            if self.eng.lookup_engine is not None:
                self.eng.lookup_append([cur])
            self.eng.step(cur, use_graph=self.eng.captured)
            lg = self.eng.logits
            if gs is not None:
                gs.apply_mask(lg, inplace=True)
            cur = sample_tok(lg, temperature, top_p, top_k, gen)
            if gs is not None:
                gs.commit_tokens([int(cur)])

    def health(self):
        st = self.eng.offload_stats()
        vram = self.eng.vram_gib()
        lookup_on = (self.sess is not None and getattr(self.sess, 'lookup', None) is not None) \
            or (self.eng.lookup_engine is not None)
        dflash_loaded = bool(self.sess is not None and getattr(self.sess, 'dflash', None) is not None)
        try:
            from welq import __version__ as _ver
        except Exception:
            _ver = '1.0.0'
        return dict(
            status='ok', model_family='nemochonk', family='nemochonk', version=str(_ver),
            checkpoint=str(self.args.checkpoint), model=self.model_id,
            kv_dtype=self.args.kv_dtype, max_ctx=int(self.args.max_ctx),
            offload_mode=self.eng.offload_mode,
            offload=st, adaptive_hit_pct=st.get('adaptive_hit_pct', 0.0),
            # legacy spec_mode alias kept as resolved mode
            spec_mode=self.resolved_spec_mode,
            requested_spec_mode=self.requested_spec_mode,
            resolved_spec_mode=self.resolved_spec_mode,
            raw_post_dflash_headroom_gib=self.raw_post_dflash_headroom_gib,
            peak_budget_gib=self.runtime_info.get('peak_budget_gib'),
            tier=self.runtime_info.get('tier'),
            text_bytes=self.runtime_info.get('text_bytes'),
            total_text_ceiling=self.runtime_info.get('total_text_ceiling'),
            total_text_slack=self.runtime_info.get('total_text_slack'),
            buckets=self.runtime_info.get('buckets'),
            t1_t2_layout=self.runtime_info.get('t1_t2_layout'),
            lookup_enabled=bool(lookup_on),
            lookup_stats=(self.sess.lookup.stats() if (self.sess is not None and self.sess.lookup is not None)
                          else self.eng.lookup_stats()),
            dflash_loaded=dflash_loaded,
            n_hits=st.get('n_hits', 0), n_misses=st.get('n_misses', 0),
            vram=vram, vram_gib=vram.get('alloc'), peak_vram_gib=vram.get('peak_reserved'),
            rss_gib=st.get('rss_gib'), load_s=self.load_s, ready=True,
            vision=(dict(loaded=bool(self.vision_manager is not None),
                         last_stats=(dict(getattr(self.vision_manager, 'last_stats', {}) or {})
                                     if self.vision_manager is not None else {}))))

    @staticmethod
    def _encode_request(server, req):
        msgs = req.get('messages') or []
        if not isinstance(msgs, list):
            raise ValueError('messages must be a list')
        tools = req.get('tools')
        if tools is not None and not isinstance(tools, list):
            raise ValueError('tools must be a list of OpenAI tool definitions')
        effort = req.get('reasoning_effort')
        if effort is None and isinstance(req.get('chat_template_kwargs'), dict):
            effort = req['chat_template_kwargs'].get('reasoning_effort')
        effort = validate_reasoning_effort(effort)
        return encode_chat(server.tok, msgs, add_generation_prompt=True,
                           reasoning_effort=effort, tools=tools)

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

            def _sse(self, obj):
                self.wfile.write(('data: ' + json.dumps(obj, ensure_ascii=False) + '\n\n').encode('utf-8'))
                self.wfile.flush()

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
                    if not isinstance(req, dict):
                        raise ValueError('request body must be a JSON object')
                    ids, image_embeds, grammar_spec = server._prepare_request(req)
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
                            toks = list(server.stream(ids, max_tokens, temperature, top_p, top_k, seed,
                                                     image_embeds=image_embeds, grammar_spec=grammar_spec))
                        text = server.tok.decode(toks, skip_special_tokens=False)
                        parsed = NemoChonkOutputParser()
                        parsed.feed(text); final_deltas, finish_reason = parsed.finish()
                        msg = {
                            'role': 'assistant',
                            'content': parsed.content,
                            'reasoning_content': parsed.reasoning_content,
                        }
                        if parsed.tool_calls:
                            msg['tool_calls'] = parsed.tool_calls
                        self._send_json(200, dict(
                            id=cid, object='chat.completion', created=created, model=model,
                            choices=[dict(index=0, message=msg,
                                           finish_reason=finish_reason)],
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
                    self._sse(first)
                    parser = NemoChonkOutputParser()
                    nt = 0
                    with server.lock:
                        for tok in server.stream(ids, max_tokens, temperature, top_p, top_k, seed,
                                                 image_embeds=image_embeds, grammar_spec=grammar_spec):
                            nt += 1
                            piece = server.tok.decode([tok], skip_special_tokens=False)
                            for delta in parser.feed(piece):
                                chunk = dict(id=cid, object='chat.completion.chunk', created=created,
                                             model=model, choices=[dict(index=0, delta=delta,
                                                                        finish_reason=None)])
                                self._sse(chunk)
                    final_deltas, finish_reason = parser.finish()
                    for delta in final_deltas:
                        chunk = dict(id=cid, object='chat.completion.chunk', created=created,
                                     model=model, choices=[dict(index=0, delta=delta,
                                                                finish_reason=None)])
                        self._sse(chunk)
                    tail = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                choices=[dict(index=0, delta={}, finish_reason=finish_reason)])
                    self._sse(tail)
                    usage_chunk = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                       choices=[], usage=dict(prompt_tokens=len(ids),
                                       completion_tokens=nt, total_tokens=len(ids) + nt))
                    self._sse(usage_chunk)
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
              f'family={server.family} requested_spec_mode={server.requested_spec_mode} '
              f'resolved_spec_mode={server.resolved_spec_mode} '
              f'raw_post_dflash_headroom_gib={server.raw_post_dflash_headroom_gib}', flush=True)
        srv.serve_forever()


def run_nemochonk_server(args):
    s = NemoChonkServer(args)
    s.run()
    return 0
