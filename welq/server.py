"""Production OpenAI-compatible HTTP server for native WELQ Qwen4 (exp130 Step 4).

Features: startup pre-warm of K=0 and MTP graphs + tokenizer before binding; short-prompt
decode fast path; lossless MTP speculative sampling for both greedy T=0 and sampled
temperature/top_p/top_k requests; automatic PrefixStateCache across multi-turn requests;
clean streaming/non-streaming parser for reasoning_content + content + structured
tool_calls; /health reporting; usage with prompt_tokens, completion_tokens, cached_tokens.
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import argparse, json, re, threading, time, uuid, sys
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
EOS = 248044
EOS_IDS = {248044, 248046}
THINK_O = 248068
THINK_C = 248069
MODEL_ID = 'qwen4-35b-welq'
_SPECIAL_RE = re.compile(r'<\|[^|>]+\|>')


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


def _hold_partial(s: str, tag: str) -> int:
    maxk = min(len(tag) - 1, len(s))
    for k in range(maxk, 0, -1):
        if s.endswith(tag[:k]):
            return len(s) - k
    return len(s)


def _parse_tool_body(body: str, call_ids: list):
    out = []
    bs = body.strip()
    if not bs:
        return out
    raw = []
    if bs[0] in '{[':
        try:
            obj = json.loads(bs)
            arr = obj if isinstance(obj, list) else [obj]
            for e in arr:
                if not isinstance(e, dict):
                    continue
                fn = e.get('function') if isinstance(e.get('function'), dict) else {}
                name = e.get('name') or fn.get('name')
                if not name:
                    continue
                args = e.get('arguments', e.get('parameters', fn.get('arguments', {})))
                if isinstance(args, str):
                    args_s = args
                else:
                    args_s = json.dumps(args, ensure_ascii=False)
                raw.append((str(name), args_s))
        except Exception:
            raw = []
    if not raw:
        for m in re.finditer(r'<function=([^>\s]+)>(.*?)</function>', body, re.S):
            name = m.group(1)
            fbody = m.group(2)
            args = {}
            for pm in re.finditer(r'<parameter=([^>\s]+)>(.*?)</parameter>', fbody, re.S):
                k = pm.group(1)
                v = pm.group(2).strip()
                try:
                    val = json.loads(v)
                except Exception:
                    val = v
                args[k] = val
            raw.append((name, json.dumps(args, ensure_ascii=False)))
    if not raw:
        try:
            obj = json.loads(bs)
            if isinstance(obj, dict) and ('name' in obj):
                args = obj.get('arguments', obj.get('parameters', {}))
                args_s = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                raw.append((str(obj['name']), args_s))
        except Exception:
            pass
    for j, (name, args_s) in enumerate(raw):
        if j < len(call_ids):
            cid = call_ids[j]
        else:
            cid = 'call_' + uuid.uuid4().hex[:24]
            call_ids.append(cid)
        out.append({'id': cid, 'type': 'function',
                    'function': {'name': name, 'arguments': args_s}})
    return out


def _scan_output(text: str, initial_think: bool, parse_tools: bool,
                 call_ids: list, final: bool):
    text = _SPECIAL_RE.sub('', text)
    i = 0; n = len(text)
    state = 'think' if initial_think else 'content'
    rp = []; cp = []; calls = []
    while i < n:
        if state == 'think':
            if text.startswith('<think>', i):
                i += len('<think>'); continue
            pos = text.find('</think>', i)
            if pos >= 0:
                rp.append(text[i:pos])
                i = pos + len('</think>')
                state = 'content'
                continue
            chunk = text[i:]
            if not final:
                chunk = chunk[:_hold_partial(chunk, '</think>')]
            rp.append(chunk)
            i = n
            break
        # content
        if text.startswith('</think>', i):
            i += len('</think>'); continue
        if text.startswith('<think>', i):
            i += len('<think>'); continue
        if parse_tools:
            pos = text.find('<tool_call>', i)
            if pos >= 0:
                cp.append(text[i:pos])
                open_len = len('<tool_call>'); close = '</tool_call>'
                close_pos = text.find(close, pos + open_len)
                if close_pos < 0:
                    if final:
                        body = text[pos + open_len:]
                        cs = _parse_tool_body(body, call_ids)
                        if cs:
                            calls.extend(cs)
                        else:
                            cp.append(text[pos:])
                        i = n
                        break
                    i = n
                    break
                body = text[pos + open_len:close_pos]
                cs = _parse_tool_body(body, call_ids)
                if cs:
                    calls.extend(cs)
                else:
                    cp.append(text[pos:close_pos + len(close)])
                i = close_pos + len(close)
                continue
            chunk = text[i:]
            if not final:
                chunk = chunk[:_hold_partial(chunk, '<tool_call>')]
            cp.append(chunk)
            i = n
            break
        cp.append(text[i:])
        i = n
        break
    return ''.join(rp), ''.join(cp), calls


class WELQServer:
    def __init__(self, args):
        from welq.engine.qwen4_engine import Qwen4Engine, PrefixStateCache, resolve_model_dir
        from welq.cli import _load_tok
        from welq.eval.qwen4_chat import _load_encoder
        from welq.engine.qwen4_vision import default_vision_path, load_processor
        self.args = args
        self.model_dir = resolve_model_dir(Path(args.checkpoint), args.model_dir)
        self.tok = _load_tok(self.model_dir)
        self.enc, self.ignore = _load_encoder(self.tok)
        self.vision_path = getattr(args, 'vision_path', None)
        if self.vision_path is None and getattr(args, 'vision', False):
            self.vision_path = str(default_vision_path())
        self.vision_enabled = bool(self.vision_path and Path(self.vision_path).exists())
        self.processor = load_processor(self.model_dir) if self.vision_enabled else None
        t0 = time.perf_counter()
        self.eng = Qwen4Engine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype,
                               verbose=False, model_dir=str(self.model_dir),
                               vision_path=(str(self.vision_path) if self.vision_enabled else None))
        if self.vision_enabled:
            self.eng.load_vision()
        self.eng.reset_state(); self.eng.capture_graph(); self.eng.reset_state()
        # Warm the K=0 HIP graph once before binding.
        self.eng.graph.replay(); torch.cuda.synchronize(); self.eng.reset_state()
        try:
            from welq.engine.native_sampling import NativeSampler
            self.sampler = NativeSampler(self.eng.ext, self.eng.device)
        except Exception:
            self.sampler = None
        self.cache = PrefixStateCache(self.eng, max_slots=args.cache_slots) if args.prefix_cache else None
        self.mtp = None
        self.session = None
        self.mtp_error = None
        if args.mtp:
            try:
                from welq.engine.qwen4_mtp import Qwen4MTP
                from welq.engine.qwen4_spec import Qwen4SpecSession
                mp = Path(args.mtp_path or os.environ.get('WELQ_MTP_PATH') or str(ROOT / 'mtp_welq.pt'))
                if not mp.exists():
                    raise FileNotFoundError(f'MTP checkpoint not found: {mp} (pass --mtp-path or set WELQ_MTP_PATH)')
                mtp_kv = 3 if self.eng.kv_dtype == 'int4' else 1
                self.mtp = Qwen4MTP(self.eng, mp, max_ctx=args.max_ctx, kv_mode=mtp_kv, verbose=False)
                self.session = Qwen4SpecSession(self.eng, self.mtp, K=args.draft_k, verbose=False)
                self.session.prewarm()
            except Exception as e:
                self.mtp_error = f'{type(e).__name__}: {e}'
                self.mtp = None; self.session = None
        # Warm engine short-prompt async prefill path (pinned staging buffers + L2).
        self.eng.reset_state()
        self.eng.prefill_chunked([0, 0], chunk_size=self.args.chunk_size)
        torch.cuda.synchronize()
        self.eng.reset_state()
        # Warm tokenizer/render path before binding.
        _ = self._encode_chat_split({'messages': [{'role': 'user', 'content': 'hi'}]})
        self.lock = threading.Lock()
        self.load_s = time.perf_counter() - t0
        print(f'[welq.server] ready {self.load_s:.2f}s ckpt={args.checkpoint} mtp={bool(self.mtp)} '
              f'draft_k={args.draft_k} kv={args.kv_dtype} max_ctx={args.max_ctx} '
              f'prefix_cache={bool(self.cache)} vision={bool(self.vision_enabled)} mtp_error={self.mtp_error}', flush=True)

    def _encode_chat_split(self, req):
        messages = req.get('messages') or []
        tools = req.get('tools')
        if not messages:
            raise ValueError('messages must be a non-empty list')
        effort = req.get('reasoning_effort', None)
        if effort is None:
            et = req.get('enable_thinking', None)
            if et is None and isinstance(req.get('chat_template_kwargs'), dict):
                et = req['chat_template_kwargs'].get('enable_thinking')
            if et is not None:
                effort = 'high' if bool(et) else 'off'
            else:
                effort = None if self.args.enable_thinking else 'off'
        if effort is not None:
            effort = str(effort).lower()
            if effort == 'medium':
                effort = 'high'
            if effort not in ('xhigh', 'high', 'low', 'off'):
                effort = 'high'
        segs = self.enc.encode(messages, tools, add_generation_prompt=True, reasoning_effort=effort)
        gen_start = len(segs)
        while gen_start > 0 and getattr(segs[gen_start - 1], 'tag', None) == 'gen':
            gen_start -= 1
        hist_segs = segs[:gen_start]
        gen_segs = segs[gen_start:]
        hist_ids = [int(x) for x in self.enc.to_tokens(hist_segs)] if hist_segs else []
        gen_ids = [int(x) for x in self.enc.to_tokens(gen_segs)] if gen_segs else []
        ids = hist_ids + gen_ids
        if not ids:
            raise ValueError('rendered prompt has zero tokens')
        # Verify split is an exact token prefix.
        import numpy as _np
        allids = [int(x) for x in self.enc.to_tokens(segs)]
        assert allids == ids, (len(allids), len(ids))
        from welq.engine.qwen4_vision import extract_images_from_messages, processor_expand
        images = extract_images_from_messages(messages)
        mm = None
        if images:
            if not self.vision_enabled:
                raise ValueError('image_url/content image provided but vision tower is not enabled (use --vision/--vision-path)')
            if self.processor is None:
                from welq.engine.qwen4_vision import load_processor
                self.processor = load_processor(self.model_dir)
            ex = processor_expand(self.processor, ids, images)
            ids = ex['ids']
            mm = dict(pixel_values=ex['pixel_values'], image_grid_thw=ex['image_grid_thw'],
                      mm_token_type_ids=ex['mm_token_type_ids'])
            hist_len = len(ids)
        else:
            hist_len = len(hist_ids)
        initial_think = bool(ids and ids[-1] == THINK_O)
        return ids, hist_len, initial_think, tools, mm

    def _encode_chat(self, req):
        return self._encode_chat_split(req)[0]

    def _sample_direct(self, temperature, top_p, top_k, presence_penalty, seen):
        if self.sampler is not None and presence_penalty == 0.0 and temperature > 0.0:
            t = self.sampler.sample_row(self.eng.logits, temperature=temperature,
                                        top_p=top_p, top_k=top_k)
            if t is not None:
                return int(t)
        return _sample_from_logits(self.eng.logits, temperature, top_p, top_k,
                                   presence_penalty, seen)

    def _gen_tokens(self, ids, hist_len, max_tokens, temperature, top_p, top_k,
                    presence_penalty, seed, info, bypass_cache=False, mm=None):
        if max_tokens <= 0:
            return
        short_fast = len(ids) <= 48
        use_mtp = (self.session is not None and presence_penalty == 0.0 and not short_fast)
        if mm is not None:
            bypass_cache = True
        if use_mtp:
            cache = None if (bypass_cache or mm is not None) else self.cache
            cached = 0
            if cache is not None:
                slot = cache.find(ids, mtp=self.session.mtp)
                if slot is not None:
                    cached = int(slot['tokens'].shape[0])
            sampled = temperature > 0.0
            gen = None
            if sampled:
                gen = torch.Generator(device=self.eng.device)
                gen.manual_seed(int(seed) if seed is not None else int(time.time() * 1000) % (2**31))
            t0 = time.perf_counter()
            with torch.no_grad():
                pending = int(self.session.prefill_cached(
                    ids, chunk_size=self.args.chunk_size, cache=cache,
                    snapshot_split=None, sync=True, sample=sampled,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    generator=gen, segment_size=None, mm=mm))
            info['cached_tokens'] = cached; info['mtp_spec'] = True
            info['prefill_s'] = time.perf_counter() - t0
            yield pending, dict(cached_tokens=cached, mtp_spec=True, first=True)
            if pending in EOS_IDS or max_tokens <= 1:
                return
            count = 1; skip_first = True
            with torch.no_grad():
                while count < max_tokens:
                    if sampled:
                        em, _ = self.session.step_sampled(temperature=temperature, top_p=top_p,
                                                          top_k=top_k, generator=gen)
                    else:
                        em, _ = self.session.step()
                    if skip_first:
                        em = em[1:]
                        skip_first = False
                    for t in em:
                        tok = int(t)
                        count += 1
                        yield tok, dict(cached_tokens=cached, mtp_spec=True)
                        if tok in EOS_IDS or count >= max_tokens:
                            return
            return
        # Direct B=1 fallback (short prompt fast path, no MTP, or presence_penalty != 0).
        cached = 0
        if mm is None and not short_fast and self.session is not None and self.cache is not None:
            self.cache.clear()
        if (not short_fast) and self.cache is not None and self.session is None and not bypass_cache and mm is None:
            slot = self.cache.find(ids, mtp=None) if 0 < hist_len < len(ids) else None
            prefix = int(slot['tokens'].shape[0]) if slot is not None else 0
            if slot is not None:
                self.cache.restore(slot, mtp=None); cached = prefix
            else:
                self.eng.reset_state()
            with torch.no_grad():
                if 0 < hist_len < len(ids):
                    if prefix < hist_len:
                        self.eng.prefill_chunked(ids[prefix:hist_len], chunk_size=self.args.chunk_size,
                                                 resume=(prefix > 0))
                        prefix = hist_len
                    self.cache.save(ids[:hist_len], mtp=None)
                    if prefix < len(ids):
                        self.eng.prefill_chunked(ids[prefix:], chunk_size=self.args.chunk_size, resume=True)
                else:
                    if prefix < len(ids):
                        self.eng.prefill_chunked(ids[prefix:], chunk_size=self.args.chunk_size,
                                                 resume=(prefix > 0))
                    self.cache.save(ids, mtp=None)
        else:
            with torch.no_grad():
                if int(self.eng.pos.item()) != 0 or len(self.eng.hist) != 2:
                    self.eng.reset_state()
                prev_cap_h = bool(getattr(self.eng, 'capture_h_stack', False))
                self.eng.capture_h_stack = False
                try:
                    if mm is not None:
                        self.eng.prefill_multimodal(ids, chunk_size=self.args.chunk_size, **mm)
                    else:
                        self.eng.prefill_chunked(ids, chunk_size=self.args.chunk_size)
                finally:
                    self.eng.capture_h_stack = prev_cap_h
        torch.cuda.synchronize()
        info['cached_tokens'] = cached; info['mtp_spec'] = False
        seen = set()
        if temperature <= 0:
            tok = int(self.eng.get_argmax())
        else:
            tok = self._sample_direct(temperature, top_p, top_k,
                                      presence_penalty, seen)
        yield tok, dict(cached_tokens=cached, mtp_spec=False, first=True)
        if tok in EOS_IDS:
            return
        seen.add(tok)
        count = 1
        with torch.no_grad():
            while count < max_tokens:
                self.eng.pre_step(tok); self.eng.graph.replay(); torch.cuda.synchronize()
                if temperature <= 0:
                    tok = int(self.eng.get_argmax())
                else:
                    tok = self._sample_direct(temperature, top_p, top_k,
                                              presence_penalty, seen)
                count += 1
                yield tok, dict(cached_tokens=cached, mtp_spec=False)
                if tok in EOS_IDS:
                    return
                seen.add(tok)

    def generate(self, req):
        ids, hist_len, initial_think, tools, mm = self._encode_chat_split(req)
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
        seed = req.get('seed', None)
        return ids, hist_len, initial_think, tools, max_tokens, stream, (temperature, top_p, top_k, presence_penalty, seed), mm

    def health_obj(self):
        cache = self.cache
        return dict(status='ok', checkpoint=str(self.args.checkpoint), kv_dtype=self.args.kv_dtype,
                    max_ctx=int(self.args.max_ctx), mtp_enabled=bool(self.session is not None),
                    mtp=bool(self.mtp is not None), draft_k=int(self.args.draft_k),
                    vision_enabled=bool(self.vision_enabled),
                    vision_loaded=bool(getattr(self.eng, 'vision', None) is not None),
                    prefix_cache_enabled=bool(cache is not None),
                    prefix_cache_hits=int(cache.hits) if cache is not None else 0,
                    prefix_cache_misses=int(cache.misses) if cache is not None else 0,
                    prefix_cache_saves=int(cache.saves) if cache is not None else 0,
                    prefix_cache_slots=(len(cache._slots) if cache is not None else 0),
                    prefix_cache_slot_bytes=(int(cache.slot_bytes) if cache is not None and cache.slot_bytes else 0),
                    vram_gib=round(torch.cuda.memory_allocated() / 2**30, 4),
                    vram_reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 4),
                    load_s=round(self.load_s, 3), mtp_error=self.mtp_error)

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
                path = self.path.split('?')[0]
                if path in ('/v1/models', '/models'):
                    obj = dict(object='list', data=[dict(id=MODEL_ID, object='model', created=0,
                               owned_by='welq', root=MODEL_ID, parent=None)])
                    self._send_json(200, obj)
                elif path == '/health':
                    self._send_json(200, server_self.health_obj())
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
                    bypass_cache = self.headers.get('X-Welq-Bypass-Cache', '') not in ('', '0', 'false', 'False')
                    ids, hist_len, initial_think, tools, max_tokens, stream, params, mm = server_self.generate(req)
                    temperature, top_p, top_k, presence_penalty, seed = params
                    parse_tools = bool(tools)
                    cid = 'chatcmpl-' + uuid.uuid4().hex[:24]
                    created = int(time.time())
                    model = str(req.get('model') or MODEL_ID)
                    info = {}
                    with server_self.lock:
                        gen = server_self._gen_tokens(ids, hist_len, max_tokens, temperature, top_p,
                                                      top_k, presence_penalty, seed, info,
                                                      bypass_cache=bypass_cache, mm=mm)
                        if not stream:
                            raw_toks = []; out_ids = []; first_t = None; cached_tokens = 0
                            mtp_spec = False
                            for tok, meta in gen:
                                if first_t is None:
                                    first_t = time.perf_counter() - t_start
                                    cached_tokens = int(meta.get('cached_tokens', 0))
                                    mtp_spec = bool(meta.get('mtp_spec', False))
                                t = int(tok); raw_toks.append(t)
                                if t not in EOS_IDS:
                                    out_ids.append(t)
                            full = server_self.tok.decode(out_ids, skip_special_tokens=False) if out_ids else ''
                            reasoning, content, calls = _scan_output(
                                full, initial_think, parse_tools, [], True)
                            if calls and content.strip() == '':
                                content = ''
                            finish = ('tool_calls' if calls else
                                      ('stop' if (raw_toks and raw_toks[-1] in EOS_IDS) or len(raw_toks) < max_tokens
                                       else 'length'))
                            total_s = time.perf_counter() - t_start
                            msg = dict(role='assistant', content=content,
                                       reasoning_content=reasoning)
                            if calls:
                                msg['tool_calls'] = calls
                            comp_tokens = len(raw_toks)
                            usage = dict(prompt_tokens=len(ids), completion_tokens=comp_tokens,
                                         total_tokens=len(ids) + comp_tokens,
                                         cached_tokens=cached_tokens,
                                         prompt_tokens_details={'cached_tokens': cached_tokens})
                            resp = dict(id=cid, object='chat.completion', created=created, model=model,
                                        choices=[dict(index=0, message=msg, finish_reason=finish)],
                                        usage=usage,
                                        welq=dict(ttft_s=round(first_t if first_t is not None else total_s, 6),
                                                  total_s=round(total_s, 6),
                                                  tok_s=round(comp_tokens / max(total_s, 1e-9), 3),
                                                  mtp_spec=bool(mtp_spec), cached_tokens=cached_tokens))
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
                        raw_toks = []; out_ids = []; first_t = None; cached_tokens = 0
                        mtp_spec = False
                        parser_call_ids = []
                        prev_r = ''; prev_c = ''; emitted_calls = 0
                        all_calls = []

                        def process_text(final=False):
                            nonlocal prev_r, prev_c, emitted_calls, all_calls
                            if not out_ids:
                                return
                            full = server_self.tok.decode(out_ids, skip_special_tokens=False)
                            if not final:
                                while full.endswith('\ufffd'):
                                    full = full[:-1]
                            r, c, calls = _scan_output(full, initial_think, parse_tools,
                                                       parser_call_ids, final)
                            if r.startswith(prev_r):
                                delta = r[len(prev_r):]
                                if delta:
                                    send_chunk(dict(reasoning_content=delta))
                                prev_r = r
                            if c.startswith(prev_c):
                                delta = c[len(prev_c):]
                                emit = bool(delta) and (not parse_tools or c.strip() != '' or not calls)
                                if emit:
                                    send_chunk(dict(content=delta))
                                    prev_c = c
                            if len(calls) > emitted_calls:
                                for idx in range(emitted_calls, len(calls)):
                                    call = calls[idx]
                                    send_chunk(dict(tool_calls=[dict(index=idx, id=call['id'],
                                                type='function',
                                                function=dict(name=call['function']['name'],
                                                              arguments=''))]))
                                    if call['function']['arguments']:
                                        send_chunk(dict(tool_calls=[dict(index=idx,
                                                    function=dict(arguments=call['function']['arguments']))]))
                                emitted_calls = len(calls)
                            all_calls = calls

                        for tok, meta in gen:
                            if first_t is None:
                                first_t = time.perf_counter() - t_start
                                cached_tokens = int(meta.get('cached_tokens', 0))
                                mtp_spec = bool(meta.get('mtp_spec', False))
                            t = int(tok); raw_toks.append(t)
                            if t not in EOS_IDS:
                                out_ids.append(t)
                                process_text(final=False)
                        process_text(final=True)
                        if all_calls and (prev_c.strip() == ''):
                            pass
                        finish = ('tool_calls' if all_calls else
                                  ('stop' if (raw_toks and raw_toks[-1] in EOS_IDS) or len(raw_toks) < max_tokens
                                   else 'length'))
                        send_chunk(dict(), finish=finish)
                        comp_tokens = len(raw_toks)
                        total_s = time.perf_counter() - t_start
                        usage = dict(prompt_tokens=len(ids), completion_tokens=comp_tokens,
                                     total_tokens=len(ids) + comp_tokens,
                                     cached_tokens=cached_tokens,
                                     prompt_tokens_details={'cached_tokens': cached_tokens})
                        done = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                    choices=[], usage=usage,
                                    welq=dict(ttft_s=round(first_t if first_t is not None else 0.0, 6),
                                              total_s=round(total_s, 6),
                                              tok_s=round(comp_tokens / max(total_s, 1e-9), 3),
                                              mtp_spec=bool(mtp_spec), cached_tokens=cached_tokens))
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
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8', 'int4'], default='bf16')
    ap.add_argument('--vision', action='store_true', help='Enable shared Qwen4 vision tower for image_url inputs')
    ap.add_argument('--vision-path', default=None, help='Path to shared vision_welq.pt (default: WELQ_VISION_PATH or ./vision_welq.pt)')
    ap.add_argument('--chunk-size', type=int, default=256)
    ap.add_argument('--mtp', action='store_true', help='Enable native MTP speculative decoding')
    ap.add_argument('--mtp-path', default=None,
                    help='Packed MTP checkpoint (default: $WELQ_MTP_PATH or ./mtp_welq.pt)')
    ap.add_argument('--draft-k', type=int, default=2, choices=[1, 2, 3])
    ap.add_argument('--default-max-tokens', type=int, default=512)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=True,
                    help='Default thinking mode (can be overridden per request with enable_thinking / reasoning_effort)')
    ap.add_argument('--prefix-cache', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--cache-slots', type=int, default=2, choices=[1, 2])
    args = ap.parse_args(argv)
    srv = WELQServer(args)
    srv.run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
