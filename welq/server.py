"""Production OpenAI-compatible HTTP server for native WELQ Qwen4 (exp130 Step 4).

Features: startup pre-warm of K=0 and MTP graphs + tokenizer before binding; short-prompt
decode fast path; lossless MTP speculative sampling for both greedy T=0 and sampled
temperature/top_p/top_k requests; automatic PrefixStateCache across multi-turn requests;
clean streaming/non-streaming parser for reasoning_content + content + structured
tool_calls; /health reporting; usage with prompt_tokens, completion_tokens, cached_tokens.
"""
from __future__ import annotations
import os
import argparse, json, re, threading, time, uuid, sys, queue, traceback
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



class _ClientGone(Exception):
    pass


def _ensure_json_vocab(self):
    if getattr(self, '_json_token_bytes', None) is not None:
        return
    tb = [self.tok.model.decode_single_token_bytes(i) for i in range(int(self.tok.vocab_size))]
    self._json_token_bytes = tb
    self._json_safe_ids = [
        i for i, b in enumerate(tb)
        if b and all(32 <= x <= 126 and x not in (34, 92) for x in b)
    ]
    qids = [i for i, b in enumerate(tb) if b == b'"']
    if not qids:
        qids = list(self.tok.model.encode('"', disallowed_special=()))
    self._json_quote_id = qids[0]
    import re as _re
    int_ids = []; num_ids = []; byte_ids = {}
    for i, b in enumerate(tb):
        if len(b) == 1 and b[0] not in byte_ids:
            byte_ids[b[0]] = i
        try:
            txt = b.decode('ascii')
        except Exception:
            continue
        if 0 < len(txt) <= 8 and _re.fullmatch(r'-?(0|[1-9]\d{0,5})', txt):
            int_ids.append(i)
        if 0 < len(txt) <= 10 and _re.fullmatch(r'-?(0|[1-9]\d{0,4})(\.\d{1,4})?', txt):
            num_ids.append(i)
    if not int_ids:
        int_ids = list(self.tok.model.encode('0', disallowed_special=()))
    if not num_ids:
        num_ids = int_ids
    self._json_num_int_ids = int_ids
    self._json_num_float_ids = num_ids
    self._json_byte_to_id = byte_ids
    self._json_lit_cache = {}
    self._json_gpu_cache = {}


def _json_gpu_ids(self, key, ids, device):
    cache = self._json_gpu_cache
    k = (key, ids[-1], len(ids))
    if k not in cache:
        cache[k] = torch.tensor(ids, dtype=torch.long, device=device)
    return cache[k]


class JSONModeConstraint:
    """Lightweight valid-JSON constrained decoder mask (exp133).

    Builds a schema-directed plan (forced literal token queues + model-chosen
    safe string / numeric tokens), applies an incremental token mask over the
    full vocab logits, and validates the final output with json.loads.
    """
    def __init__(self, server, response_format):
        self.server = server
        self.tok_model = server.tok.model
        server._ensure_json_vocab()
        self.safe_ids = server._json_safe_ids
        self.quote_id = server._json_quote_id
        self.plan = []
        self.buf = bytearray()
        self.idx = 0
        rtype = response_format.get('type')
        if rtype == 'json_object':
            self._add_lit('{"result": "')
            self.plan.append(dict(kind='str', max_tok=4, tok=0, bytes=0))
            self._add_lit('}')
        else:
            js = response_format.get('json_schema')
            if isinstance(js, dict) and isinstance(js.get('schema'), dict):
                schema = js['schema']
            elif isinstance(response_format.get('schema'), dict):
                schema = response_format['schema']
            else:
                schema = response_format if isinstance(response_format, dict) else {'type': 'object'}
            self._build(schema)
        for seg in self.plan:
            if seg['kind'] == 'lit':
                seg['ids'] = self._encode_lit(seg['text'])
                seg['pos'] = 0

    def _encode_lit(self, text):
        cache = self.server._json_lit_cache
        if text in cache:
            return list(cache[text])
        ids = list(self.tok_model.encode(text, disallowed_special=()))
        if self.tok_model.decode(ids) != text:
            ids = []
            for b in text.encode('utf-8'):
                if b not in self.server._json_byte_to_id:
                    raise ValueError(f'cannot encode JSON literal {text!r}')
                ids.append(self.server._json_byte_to_id[b])
        cache[text] = tuple(ids)
        return ids

    def _add_lit(self, text):
        self.plan.append(dict(kind='lit', text=text))

    @staticmethod
    def _schema_type(schema):
        t = schema.get('type')
        if isinstance(t, list):
            t = next((x for x in t if x != 'null'), 'string')
        if not t:
            if 'properties' in schema:
                t = 'object'
            elif 'items' in schema:
                t = 'array'
            else:
                t = 'string'
        return str(t)

    def _build(self, schema):
        if not isinstance(schema, dict):
            schema = {'type': 'string'}
        if 'const' in schema:
            self._add_lit(json.dumps(schema['const'], ensure_ascii=False)); return
        if isinstance(schema.get('enum'), list) and schema['enum']:
            self._add_lit(json.dumps(schema['enum'][0], ensure_ascii=False)); return
        for comb in ('anyOf', 'oneOf', 'allOf'):
            if isinstance(schema.get(comb), list) and schema[comb]:
                self._build(schema[comb][0]); return
        t = self._schema_type(schema)
        if t == 'object':
            props = schema.get('properties') if isinstance(schema.get('properties'), dict) else {}
            req = schema.get('required') if isinstance(schema.get('required'), list) else []
            names = [str(k) for k in props.keys()]
            for r in req:
                if str(r) not in names:
                    names.append(str(r))
            names = names[:8]
            self._add_lit('{')
            for i, name in enumerate(names):
                if i:
                    self._add_lit(', ')
                self._add_lit(json.dumps(name, ensure_ascii=False) + ': ')
                sub = props.get(name, {'type': 'string'})
                self._build(sub if isinstance(sub, dict) else {'type': 'string'})
            self._add_lit('}')
        elif t == 'array':
            minit = int(schema.get('minItems') or 0)
            maxit = schema.get('maxItems')
            n = max(1, minit)
            if maxit is not None:
                n = min(n, int(maxit))
            n = min(n, 2)
            if maxit == 0:
                n = 0
            items = schema.get('items') if isinstance(schema.get('items'), dict) else {'type': 'string'}
            self._add_lit('[')
            for i in range(n):
                if i:
                    self._add_lit(', ')
                self._build(items)
            self._add_lit(']')
        elif t == 'string':
            self._add_lit('"')
            self.plan.append(dict(kind='str', max_tok=4, tok=0, bytes=0))
        elif t in ('integer', 'number'):
            self.plan.append(dict(kind='num', integer=(t == 'integer')))
        elif t == 'boolean':
            self._add_lit('true')
        elif t == 'null':
            self._add_lit('null')
        else:
            self._add_lit('"')
            self.plan.append(dict(kind='str', max_tok=4, tok=0, bytes=0))

    def done(self):
        return self.idx >= len(self.plan)

    def expected_kind(self):
        if self.done():
            return ('done', None)
        seg = self.plan[self.idx]
        if seg['kind'] == 'lit':
            return ('lit', seg['ids'][seg['pos']])
        if seg['kind'] == 'num':
            return ('num', bool(seg['integer']))
        return ('str', seg['bytes'] >= 24 or seg['tok'] >= seg['max_tok'])

    def allowed_ids(self):
        if self.done():
            return []
        seg = self.plan[self.idx]
        if seg['kind'] == 'lit':
            return [seg['ids'][seg['pos']]]
        if seg['kind'] == 'num':
            return self.server._json_num_int_ids if seg['integer'] else self.server._json_num_float_ids
        if seg['bytes'] >= 24 or seg['tok'] >= seg['max_tok']:
            return [self.quote_id]
        return self.safe_ids + [self.quote_id]

    def accept(self, token):
        assert not self.done(), 'accept after JSON constraint done'
        seg = self.plan[self.idx]
        b = self.server._json_token_bytes[int(token)]
        if seg['kind'] == 'lit':
            assert int(token) == int(seg['ids'][seg['pos']]), (token, seg)
            self.buf.extend(b)
            seg['pos'] += 1
            if seg['pos'] >= len(seg['ids']):
                self.idx += 1
        elif seg['kind'] == 'num':
            self.buf.extend(b)
            self.idx += 1
        else:
            if int(token) == self.quote_id:
                self.buf.extend(b); self.idx += 1
            else:
                self.buf.extend(b)
                seg['tok'] += 1; seg['bytes'] += len(b)

    def sample_token(self, logits, temperature=0.0, top_p=1.0, top_k=0):
        if self.done():
            return EOS
        kind, info = self.expected_kind()
        if kind == 'lit':
            return int(info)
        if kind == 'str' and info:  # forced closing quote
            return int(self.quote_id)
        if kind == 'num':
            ids = self.server._json_num_int_ids if info else self.server._json_num_float_ids
            key = 'num_int' if info else 'num_float'
        else:
            ids = self.safe_ids + [self.quote_id]
            key = 'str_safe'
        gidx = self.server._json_gpu_ids(key, ids, logits.device)
        vals = logits.detach().float().index_select(0, gidx)
        if temperature is None or float(temperature) <= 0.0:
            pos = int(torch.argmax(vals).item())
        else:
            x = vals / float(temperature)
            if top_k and int(top_k) > 0:
                k = min(int(top_k), x.numel())
                vv, ii = torch.topk(x, k)
                x = torch.full_like(x, float('-inf')); x[ii] = vv
            if top_p and 0.0 < float(top_p) < 1.0:
                vv, ii = torch.sort(x, descending=True)
                pr = torch.softmax(vv, -1); cum = torch.cumsum(pr, -1)
                mask = cum > float(top_p); keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
                x = torch.full_like(x, float('-inf')); x[ii[keep]] = vv[keep]
            pos = int(torch.multinomial(torch.softmax(x, -1), 1).item())
        return int(gidx[pos].item())

    def text(self):
        return bytes(self.buf).decode('utf-8', errors='strict')


def _json_type_ok(val, typ):
    if typ == 'string': return isinstance(val, str)
    if typ == 'integer': return isinstance(val, int) and not isinstance(val, bool)
    if typ == 'number': return isinstance(val, (int, float)) and not isinstance(val, bool)
    if typ == 'boolean': return isinstance(val, bool)
    if typ == 'null': return val is None
    if typ == 'array': return isinstance(val, list)
    if typ == 'object': return isinstance(val, dict)
    if isinstance(typ, list): return any(_json_type_ok(val, t) for t in typ)
    return True


def _validate_schema(val, schema):
    if not isinstance(schema, dict):
        return True
    if isinstance(schema.get('type'), list):
        return any(_validate_schema(val, dict(schema, type=t)) for t in schema['type'])
    if 'type' in schema:
        typ = schema['type']
        if not _json_type_ok(val, typ):
            return False
        if typ == 'object':
            if not isinstance(val, dict):
                return False
            for req in schema.get('required') or []:
                if req not in val:
                    return False
            props = schema.get('properties') or {}
            for k, sub in props.items():
                if k in val and not _validate_schema(val[k], sub):
                    return False
        elif typ == 'array' and isinstance(schema.get('items'), dict):
            for item in val:
                if not _validate_schema(item, schema['items']):
                    return False
    if 'enum' in schema and val not in schema['enum']:
        return False
    if 'const' in schema and val != schema['const']:
        return False
    return True


def validate_json_response(text, response_format):
    try:
        obj = json.loads(text)
    except Exception as e:
        return False, None, f'json.loads: {e}'
    if not isinstance(response_format, dict):
        return True, obj, 'ok'
    if response_format.get('type') == 'json_object':
        if not isinstance(obj, (dict, list)):
            return False, obj, 'json_object must be object/array'
        return True, obj, 'ok'
    if response_format.get('type') == 'json_schema':
        js = response_format.get('json_schema')
        schema = js.get('schema') if isinstance(js, dict) and isinstance(js.get('schema'), dict) else response_format.get('schema')
        if not isinstance(schema, dict):
            return True, obj, 'ok'
        ok = _validate_schema(obj, schema)
        return bool(ok), obj, ('ok' if ok else 'schema mismatch')
    return True, obj, 'ok'



class _BatchJob:
    __slots__ = ('id', 'ids', 'max_tokens', 'temperature', 'top_p', 'top_k', 'seed',
                 'cancel_event', 'out_q', 'gen', 'slot', 'tokens_emitted', 'pending_token',
                 'last_token', 'done', 'seen', 'first_meta', 'submitted_at',
                 'mtp_active', 'mtp_steps', 'mtp_skip_first')
    def __init__(self, jid, ids, max_tokens, temperature, top_p, top_k, seed, cancel_event, gen):
        self.id = jid; self.ids = list(ids); self.max_tokens = int(max_tokens)
        self.temperature = float(temperature); self.top_p = float(top_p); self.top_k = int(top_k)
        self.seed = seed; self.cancel_event = cancel_event if cancel_event is not None else threading.Event()
        self.out_q = queue.Queue(); self.gen = gen; self.slot = None
        self.tokens_emitted = 0; self.pending_token = None; self.last_token = None
        self.done = False; self.seen = set(); self.first_meta = True
        self.submitted_at = time.perf_counter()
        self.mtp_active = False; self.mtp_steps = 0; self.mtp_skip_first = True


class _ContinuousBatcher:
    """exp134 lightweight continuous-batching scheduler (max_batch 2..4).

    Owns all engine GPU work on one worker thread.  One active request runs the
    dedicated B=1 graph path; 2..4 overlapping requests are prefilled one-by-one
    into isolated Qwen4Batch slots and stepped together with the small-M union
    kernels.  Finished/cancelled slots are reaped and compacted immediately.
    """
    def __init__(self, server, max_batch):
        self.server = server
        self.max_batch = int(max_batch)
        assert 1 <= self.max_batch <= 4
        self.eng = server.eng
        self.active = []
        self.pending = []
        self.single_mode = False
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.stop = False
        self._jid = 0
        self.batch = None
        if self.max_batch >= 2:
            from welq.engine.qwen4_batch import Qwen4Batch
            self.batch = Qwen4Batch(self.eng, max_batch=self.max_batch)
            self.batch.capture_graphs(tuple(range(2, self.max_batch + 1)))
            # Engine global state is not touched by batch graph capture; clear it.
            self.eng.reset_state()
        self.thread = threading.Thread(target=self._run, name='welq-batch', daemon=True)
        self.thread.start()

    def submit(self, ids, max_tokens, temperature, top_p, top_k, seed, info, cancel_event):
        gen = None
        if temperature > 0.0:
            gen = torch.Generator(device=self.eng.device)
            gen.manual_seed(int(seed) if seed is not None else int(time.time() * 1000) % (2 ** 31))
        with self.cond:
            self._jid += 1
            job = _BatchJob(self._jid, ids, max_tokens, temperature, top_p, top_k, seed,
                            cancel_event, gen)
            self.pending.append(job)
            self.cond.notify_all()
        return job

    def wake(self):
        with self.cond:
            self.cond.notify_all()

    def _sample(self, job, logits_row, argmax_val):
        if job.temperature <= 0.0:
            return int(argmax_val)
        if self.server.sampler is not None:
            try:
                t = self.server.sampler.sample_row(logits_row, temperature=job.temperature,
                                                   top_p=job.top_p, top_k=job.top_k,
                                                   generator=job.gen)
                if t is not None:
                    return int(t)
            except Exception:
                pass
        return _sample_from_logits(logits_row, job.temperature, job.top_p, job.top_k,
                                   0.0, job.seen)

    def _emit(self, job, tok):
        tok = int(tok)
        meta = dict(cached_tokens=0, mtp_spec=False, first=bool(job.first_meta))
        job.first_meta = False
        job.out_q.put((tok, meta))
        job.seen.add(tok)
        job.tokens_emitted += 1
        job.last_token = tok
        if tok in EOS_IDS or job.tokens_emitted >= job.max_tokens:
            job.done = True
            job.out_q.put(None)

    def _finish_cancel(self, job):
        job.done = True
        try:
            job.out_q.put(None)
        except Exception:
            pass

    def _prefill(self, job, use_mtp=False):
        eng = self.eng
        sess = getattr(self.server, 'session', None)
        if use_mtp and sess is not None:
            try:
                sampled = job.temperature > 0.0
                tok = int(sess.prefill_cached(
                    job.ids, chunk_size=self.server.args.chunk_size, cache=None,
                    snapshot_split=None, sync=True, sample=sampled,
                    temperature=job.temperature, top_p=job.top_p, top_k=job.top_k,
                    generator=job.gen, segment_size=None, mm=None))
                torch.cuda.synchronize()
                job.mtp_active = True; job.mtp_steps = 0; job.mtp_skip_first = True
                job.pending_token = tok
                self._emit(job, tok)
                return
            except Exception:
                traceback.print_exc()
                job.mtp_active = False
                sess = None
        eng.reset_state()
        prev_cap = bool(getattr(eng, 'capture_h_stack', False))
        eng.capture_h_stack = False
        try:
            eng.prefill_chunked(job.ids, chunk_size=self.server.args.chunk_size)
        finally:
            eng.capture_h_stack = prev_cap
        torch.cuda.synchronize()
        if job.temperature <= 0.0:
            tok = int(eng.get_argmax())
        else:
            tok = self._sample(job, eng.logits, int(eng.get_argmax()))
        job.pending_token = tok
        self._emit(job, tok)

    def _convert_mtp_to_backbone(self, job):
        """Leave MTP single-stream mode: materialize the next (bonus) token so the
        backbone slot invariant (hist excludes pending_token) holds for batch mode."""
        if not job.mtp_active:
            return
        sess = self.server.session
        if job.mtp_steps > 0 and not job.done:
            bonus = int(sess.pending)
            job.pending_token = bonus
            self._emit(job, bonus)
        elif not job.done:
            job.pending_token = int(sess.pending)
        job.mtp_active = False

    def _admit_pending(self):
        while self.pending and len(self.active) < self.max_batch:
            job = self.pending.pop(0)
            if job.cancel_event.is_set():
                self._finish_cancel(job); continue
            if self.active and self.single_mode:
                job0 = self.active[0]
                self._convert_mtp_to_backbone(job0)
                if job0.done:
                    self.active.clear()
                    self.single_mode = False
                else:
                    self.batch.copy_engine_to_slot(0)
                    job0.slot = 0
                    self.single_mode = False
            use_mtp = (len(self.active) == 0 and getattr(self.server, 'session', None) is not None)
            self._prefill(job, use_mtp=use_mtp)
            if job.done:
                # Prompt produced only the final token (EOS/max_tokens=1): no slot retained.
                continue
            if not self.active:
                self.active.append(job)
                job.slot = None
                self.single_mode = True
            else:
                slot = len(self.active)
                self.batch.copy_engine_to_slot(slot)
                job.slot = slot
                self.active.append(job)
                self.single_mode = False

    def _reap(self):
        # Remove finished/cancelled jobs and compact slots, preserving remaining streams.
        changed = False
        for i in range(len(self.active) - 1, -1, -1):
            job = self.active[i]
            if job.done or job.cancel_event.is_set():
                if not job.done:
                    self._finish_cancel(job)
                if not self.single_mode:
                    last = len(self.active) - 1
                    if i != last:
                        self.batch.move_slot(i, last)
                        self.active[last].slot = i
                    self.active.pop(i)
                    changed = True
                else:
                    self.active.pop(i)
                    changed = True
                if not self.active:
                    self.single_mode = False
        if self.active and len(self.active) == 1 and not self.single_mode:
            self.batch.copy_slot_to_engine(0)
            self.active[0].slot = None
            self.single_mode = True
        return changed

    def _decode_tick(self):
        eng = self.eng
        if not self.active:
            return
        if len(self.active) == 1 and self.single_mode:
            job = self.active[0]
            if job.mtp_active and getattr(self.server, 'session', None) is not None:
                sess = self.server.session
                if job.temperature <= 0.0:
                    em, _rec = sess.step()
                else:
                    em, _rec = sess.step_sampled(temperature=job.temperature, top_p=job.top_p,
                                                 top_k=job.top_k, generator=job.gen)
                job.mtp_steps += 1
                if job.mtp_skip_first:
                    em = em[1:]; job.mtp_skip_first = False
                for tok in em:
                    if job.done:
                        break
                    self._emit(job, tok)
                job.pending_token = int(sess.pending)
                return
            tok = int(job.pending_token)
            eng.pre_step(tok)
            eng.graph.replay()
            torch.cuda.synchronize()
            nxt = self._sample(job, eng.logits, int(eng.get_argmax()))
            job.pending_token = nxt
            self._emit(job, nxt)
            return
        # Batched path: active jobs are slots 0..M-1.
        M = len(self.active)
        assert 2 <= M <= self.max_batch, M
        toks = [int(j.pending_token) for j in self.active]
        self.batch.step(toks, sync=True)
        args = self.batch.argmax_m[:M].detach().cpu().tolist()
        for t, job in enumerate(self.active):
            if job.temperature <= 0.0:
                nxt = int(args[t])
            else:
                nxt = self._sample(job, self.batch.logits_m[t], int(args[t]))
            job.pending_token = nxt
            self._emit(job, nxt)

    def _run(self):
        while not self.stop:
            with self.cond:
                if not self.pending and not self.active:
                    self.cond.wait(timeout=0.05)
            try:
                self._reap()
                self._admit_pending()
                self._reap()
                if self.active:
                    self._decode_tick()
                    self._reap()
            except Exception:
                traceback.print_exc()
                # Fail all active jobs rather than wedging the server.
                for job in list(self.active):
                    self._finish_cancel(job)
                self.active.clear()
                self.single_mode = False
                self.eng.reset_state()

    def stats(self):
        with self.lock:
            return dict(active=len(self.active), pending=len(self.pending),
                        single=bool(self.single_mode))

class WELQServer:
    _ensure_json_vocab = _ensure_json_vocab
    _json_gpu_ids = _json_gpu_ids

    def __init__(self, args):
        from welq.engine.qwen4_engine import Qwen4Engine, PrefixStateCache, resolve_model_dir
        from welq.cli import _load_tok
        from welq.eval.qwen4_chat import _load_encoder
        from welq.engine.qwen4_vision import default_vision_path, load_processor
        self.args = args
        self.model_dir = resolve_model_dir(Path(args.checkpoint), args.model_dir)
        self.tok = _load_tok(self.model_dir)
        self.enc, self.ignore = _load_encoder(self.tok)
        self.vision_cpu_offload = bool(getattr(args, 'vision_cpu_offload', False))
        self.vision_path = getattr(args, 'vision_path', None)
        if self.vision_path is None and getattr(args, 'vision', False):
            ck = Path(args.checkpoint)
            for cand in (ck / 'vision_welq.safetensors', ck / 'vision_welq.pt'):
                if cand.exists():
                    self.vision_path = str(cand); break
            if self.vision_path is None:
                self.vision_path = str(default_vision_path())
        self.vision_enabled = bool(self.vision_path and Path(self.vision_path).exists())
        self.processor = load_processor(self.model_dir) if self.vision_enabled else None
        t0 = time.perf_counter()
        from welq.engine.offload.config import config_from_args
        oc = config_from_args(args)
        self.eng = Qwen4Engine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype,
                               verbose=False, model_dir=str(self.model_dir),
                               vision_path=(str(self.vision_path) if self.vision_enabled else None),
                               engram_offload=getattr(args, 'engram_offload', 'auto'),
                               engram_mlock=bool(getattr(args, 'engram_mlock', False)),
                               offload=oc.mode, vram_budget_gb=oc.vram_budget_gb,
                               ram_budget_gb=oc.ram_budget_gb,
                               offload_cpu_threads=oc.cpu_threads,
                               prefill_head_alias=oc.prefill_head_alias,
                               engram_direct_io=oc.engram_direct_io,
                               offload_experts=oc.experts_path,
                               offload_admit_margin=oc.admit_margin,
                               offload_policy=oc.policy,
                               kv_vram_fraction=getattr(args, 'kv_vram_fraction', 1.0),
                               qsa_indexer_dtype=getattr(args, 'qsa_indexer_dtype', 'fp32'))
        if self.vision_enabled:
            self.eng.load_vision(cpu_offload=self.vision_cpu_offload)
        self.eng.reset_state(); self.eng.capture_graph(); self.eng.reset_state()
        # Warm the K=0 HIP graph once before binding.
        self.eng.graph.replay(); torch.cuda.synchronize(); self.eng.reset_state()
        try:
            from welq.engine.native_sampling import NativeSampler
            self.sampler = NativeSampler(self.eng.ext, self.eng.device)
        except Exception:
            self.sampler = None
        self.spec_mode = getattr(args, 'spec_mode', None)
        if self.spec_mode is None:
            self.spec_mode = 'dflash2' if getattr(args, 'dflash2', False) else (
                'mtp' if args.mtp else 'none')
        self.cache = (PrefixStateCache(self.eng, max_slots=args.cache_slots)
                      if (args.prefix_cache and self.spec_mode in ('none', 'mtp')) else None)
        self.mtp = None
        self.session = None
        self.dflash2 = None
        self.mtp_error = None
        if self.spec_mode in ('dflash2', 'dmtp'):
            try:
                from welq.engine.qwen4_dflash2 import Qwen4DFlash2, resolve_dflash2_dir
                from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession
                ddir = resolve_dflash2_dir(getattr(args, 'dflash2_path', None), args.checkpoint)
                self.dflash2 = Qwen4DFlash2(self.eng, model_dir=ddir, verbose=False,
                                            quant=getattr(args, 'dflash2_quant', 'bf16'))
                mtp = None
                if self.spec_mode == 'dmtp':
                    from welq.engine.qwen4_mtp import Qwen4MTP
                    mp_arg = args.mtp_path or os.environ.get('WELQ_MTP_PATH')
                    if mp_arg:
                        mp = Path(mp_arg)
                    else:
                        ck = Path(args.checkpoint)
                        cands = [ck / 'mtp_welq.safetensors', ck / 'mtp_welq.pt', ROOT / 'mtp_welq.pt']
                        mp = next((c for c in cands if c.exists()), cands[-1])
                    if not mp.exists():
                        raise FileNotFoundError(f'MTP checkpoint not found: {mp} (pass --mtp-path or set WELQ_MTP_PATH)')
                    mtp_kv = 3 if self.eng.kv_dtype == 'int4' else 1
                    mtp = Qwen4MTP(self.eng, mp, max_ctx=args.max_ctx, kv_mode=mtp_kv, verbose=False)
                self.mtp = mtp
                self.session = Qwen4DFlashSession(
                    self.eng, self.dflash2, mtp=mtp, spec_mode=self.spec_mode,
                    dspark_thresh=getattr(args, 'dspark_thresh', None), verbose=False)
                self.session.prewarm(all_m=(getattr(args, 'dspark_thresh', None) is not None))
            except Exception as e:
                self.mtp_error = f'{type(e).__name__}: {e}'
                self.mtp = None; self.session = None; self.dflash2 = None
        elif self.spec_mode == 'dspine2':
            try:
                from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
                from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session, resolve_dspine2_dir
                ddir = resolve_dspine2_dir(getattr(args, 'dspine2_path', None), args.checkpoint)
                if (Path(ddir) / 'dspine2_int8_meta.json').exists():
                    draft = Qwen4DSpine2DraftModel.from_int8(ddir, target_engine=None,
                                                             device=self.eng.device)
                else:
                    draft = Qwen4DSpine2DraftModel.from_packed(ddir, target_engine=None,
                                                               device=self.eng.device)
                self.session = Qwen4DSpine2Session(
                    self.eng, draft, spec_mode='dspine2',
                    dspark_thresh=getattr(args, 'dspark_thresh', None), verbose=False)
                self.session.prewarm(all_m=(getattr(args, 'dspark_thresh', None) is not None))
            except Exception as e:
                self.mtp_error = f'{type(e).__name__}: {e}'
                self.session = None
        elif self.spec_mode == 'mtp' or args.mtp:
            try:
                from welq.engine.qwen4_mtp import Qwen4MTP
                from welq.engine.qwen4_spec import Qwen4SpecSession
                mp_arg = args.mtp_path or os.environ.get('WELQ_MTP_PATH')
                if mp_arg:
                    mp = Path(mp_arg)
                else:
                    ck = Path(args.checkpoint)
                    cands = [ck / 'mtp_welq.safetensors', ck / 'mtp_welq.pt', ROOT / 'mtp_welq.pt']
                    mp = next((c for c in cands if c.exists()), cands[-1])
                if not mp.exists():
                    raise FileNotFoundError(f'MTP checkpoint not found: {mp} (pass --mtp-path or set WELQ_MTP_PATH)')
                mtp_kv = 3 if self.eng.kv_dtype == 'int4' else 1
                self.mtp = Qwen4MTP(self.eng, mp, max_ctx=args.max_ctx, kv_mode=mtp_kv, verbose=False)
                self.session = Qwen4SpecSession(self.eng, self.mtp, K=min(args.draft_k, 5), verbose=False,
                                               conf_thresh=getattr(args, 'mtp_conf_thresh', None),
                                               suffix_draft=getattr(args, 'suffix_draft', False),
                                               kmax=getattr(args, 'mtp_kmax', 5))
                self.session.prewarm()
                if self.vision_cpu_offload:
                    # free ~63 MB verify backup buffers while idle; step() re-ensures them
                    self.session.ver.release_backup_buffers()
                    torch.cuda.empty_cache()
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
        self.stats_lock = threading.Lock()
        self.served_requests = 0
        self.queued_requests = 0
        self.cancelled_requests = 0
        self.last_cancel_ms = 0.0
        self.last_cancel_tokens = 0
        self.last_cancel_steps = 0
        self.vision_warmup_ms = 0.0
        if self.vision_enabled:
            self._warm_vision()
        self.batcher = None
        self.max_batch = int(getattr(args, 'max_batch', 1))
        if self.max_batch > 1:
            self.batcher = _ContinuousBatcher(self, self.max_batch)
        self.load_s = time.perf_counter() - t0
        print(f'[welq.server] ready {self.load_s:.2f}s ckpt={args.checkpoint} mtp={bool(self.mtp)} '
              f'spec_mode={self.spec_mode} dflash2={bool(self.dflash2 is not None)} '
              f'engram_offload={getattr(self.eng, "engram_mode", None)} '
              f'draft_k={args.draft_k} kv={args.kv_dtype} max_ctx={args.max_ctx} '
              f'prefix_cache={bool(self.cache)} vision={bool(self.vision_enabled)} '
              f'vision_offload={self.vision_cpu_offload} vision_warm={self.vision_warmup_ms:.0f}ms '
              f'max_batch={self.max_batch} mtp_error={self.mtp_error}', flush=True)

    def _warm_vision(self):
        """Warm vision tower + multimodal prefill path so first image request has no cold-start spike."""
        from PIL import Image, ImageDraw
        import io, base64
        im = Image.new('RGB', (448, 448), (235, 235, 235))
        dr = ImageDraw.Draw(im)
        dr.rectangle((40, 40, 220, 200), outline=(0, 0, 0), width=4)
        dr.rectangle((240, 240, 400, 400), fill=(250, 220, 40))
        dr.text((60, 260), 'warmup 1234', fill=(0, 0, 0))
        buf = io.BytesIO(); im.save(buf, format='PNG')
        uri = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
        req = {'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Reply with OK.'},
            {'type': 'image_url', 'image_url': {'url': uri}}]}],
            'reasoning_effort': 'off'}
        t0 = time.perf_counter()
        try:
            ids, hist_len, think, tools, mm, _anchor = self._encode_chat_split(req)
            if self.session is not None:
                self.session.prefill_cached(ids, chunk_size=self.args.chunk_size, cache=None,
                                            sync=True, sample=False, mm=mm)
                self.eng.reset_state()
                if self.mtp is not None:
                    self.mtp.reset_state()
                self.session.pending = None
            else:
                self.eng.reset_state()
                self.eng.prefill_multimodal(ids, chunk_size=self.args.chunk_size, **mm)
                self.eng.reset_state()
            torch.cuda.synchronize()
        except Exception as e:
            print(f'[welq.server] vision warmup failed: {type(e).__name__}: {e}', flush=True)
            try:
                self.eng.reset_state()
            except Exception:
                pass
        self.vision_warmup_ms = (time.perf_counter() - t0) * 1000.0

    def _finalize_cache(self, ids=None):
        """Save latest end-state slot after a normal completion (dual-anchor cache)."""
        if self.cache is None:
            return
        try:
            p = int(self.eng.pos.item())
            toks = [int(x) for x in self.eng.hist[2:]]
            if p > 0 and p == len(toks):
                self.cache.save(mtp=(self.session.mtp if self.session is not None else None),
                                kind='latest')
        except Exception as e:
            self._last_finalize_error = f'{type(e).__name__}: {e}'
        if self.vision_cpu_offload and self.session is not None and getattr(self.session, 'ver', None) is not None:
            try:
                self.session.ver.release_backup_buffers()
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _encode_chat_split(self, req):
        messages = req.get('messages') or []
        tools = req.get('tools')
        if not messages:
            raise ValueError('messages must be a non-empty list')
        rf = req.get('response_format')
        json_req = isinstance(rf, dict) and rf.get('type') in ('json_object', 'json_schema')
        effort = req.get('reasoning_effort', None)
        if effort is None and not json_req:
            et = req.get('enable_thinking', None)
            if et is None and isinstance(req.get('chat_template_kwargs'), dict):
                et = req['chat_template_kwargs'].get('enable_thinking')
            if et is not None:
                effort = 'high' if bool(et) else 'off'
            else:
                effort = None if self.args.enable_thinking else 'off'
        if json_req and effort is None:
            effort = 'off'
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
        anchor_len = 0
        if mm is None:
            try:
                sys_msgs = [m for m in messages if isinstance(m, dict) and m.get('role') == 'system']
                if sys_msgs:
                    segs_s = self.enc.encode(sys_msgs, tools, add_generation_prompt=False,
                                             reasoning_effort=effort)
                    ids_s = [int(x) for x in self.enc.to_tokens(segs_s)] if segs_s else []
                    l = 0
                    while l < min(len(ids_s), len(ids)) and ids_s[l] == ids[l]:
                        l += 1
                    if 64 <= l < len(ids):
                        anchor_len = l
            except Exception:
                anchor_len = 0
        return ids, hist_len, initial_think, tools, mm, anchor_len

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
                    presence_penalty, seed, info, bypass_cache=False, mm=None,
                    anchor_len=0, constraint=None, cancel_event=None):
        if max_tokens <= 0:
            return
        def cancelled():
            return cancel_event is not None and cancel_event.is_set()
        if cancelled():
            info['cancelled'] = True
            return
        if (getattr(self, 'batcher', None) is not None and constraint is None and mm is None
                and presence_penalty == 0.0):
            job = self.batcher.submit(ids, max_tokens, temperature, top_p, top_k, seed,
                                      info, cancel_event)
            try:
                while True:
                    item = job.out_q.get()
                    if item is None:
                        break
                    yield item
            finally:
                if not job.done:
                    job.cancel_event.set()
                    self.batcher.wake()
            return
        short_fast = len(ids) <= 48
        use_mtp = (self.session is not None and presence_penalty == 0.0 and not short_fast
                   and constraint is None and mm is None)
        if mm is not None or constraint is not None:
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
            snap_split = anchor_len if (0 < int(anchor_len) < len(ids)) else None
            with torch.no_grad():
                pending = int(self.session.prefill_cached(
                    ids, chunk_size=self.args.chunk_size, cache=cache,
                    snapshot_split=snap_split, sync=True, sample=sampled,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    generator=gen, segment_size=None, mm=mm))
            info['cached_tokens'] = cached; info['mtp_spec'] = True
            info['prefill_s'] = time.perf_counter() - t0
            if cached:
                info['cache_hit_kind'] = getattr(cache, 'last_hit_kind', None)
            yield pending, dict(cached_tokens=cached, mtp_spec=True, first=True)
            if pending in EOS_IDS or max_tokens <= 1:
                info['json_done'] = bool(constraint is not None and constraint.done())
                return
            count = 1; skip_first = True
            with torch.no_grad():
                while count < max_tokens:
                    if cancelled():
                        info['cancelled'] = True
                        return
                    if sampled:
                        em, _ = self.session.step_sampled(temperature=temperature, top_p=top_p,
                                                          top_k=top_k, generator=gen)
                    else:
                        em, _ = self.session.step()
                    if cancelled():
                        info['cancelled'] = True
                        return
                    if skip_first:
                        em = em[1:]
                        skip_first = False
                    for t in em:
                        if cancelled():
                            info['cancelled'] = True
                            return
                        tok = int(t)
                        count += 1
                        yield tok, dict(cached_tokens=cached, mtp_spec=True)
                        if tok in EOS_IDS or count >= max_tokens:
                            return
            return
        # Direct B=1 path (short prompt, constraint/JSON mode, no MTP, or presence_penalty != 0).
        cached = 0
        if constraint is not None:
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
        elif (not short_fast) and self.cache is not None and self.session is None and not bypass_cache and mm is None:
            slot = self.cache.find(ids, mtp=None)
            prefix = 0
            if slot is not None:
                self.cache.restore(slot, mtp=None); prefix = int(slot['tokens'].shape[0]); cached = prefix
                info['cache_hit_kind'] = getattr(self.cache, 'last_hit_kind', None)
            elif int(self.eng.pos.item()) != 0 or len(self.eng.hist) != 2:
                self.eng.reset_state()
            with torch.no_grad():
                if anchor_len and 0 < int(anchor_len) < len(ids) and prefix < int(anchor_len):
                    if prefix == 0 and (int(self.eng.pos.item()) != 0 or len(self.eng.hist) != 2):
                        self.eng.reset_state()
                    self.eng.prefill_chunked(ids[prefix:int(anchor_len)],
                                             chunk_size=self.args.chunk_size, resume=(prefix > 0))
                    prefix = int(anchor_len)
                    self.cache.save(ids[:prefix], mtp=None, kind='anchor')
                if prefix < len(ids):
                    self.eng.prefill_chunked(ids[prefix:], chunk_size=self.args.chunk_size,
                                             resume=(prefix > 0))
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
        if cancelled():
            info['cancelled'] = True
            return
        torch.cuda.synchronize()
        info['cached_tokens'] = cached; info['mtp_spec'] = False
        seen = set()
        if constraint is not None:
            tok = constraint.sample_token(self.eng.logits, temperature, top_p, top_k)
            constraint.accept(tok)
        elif temperature <= 0:
            tok = int(self.eng.get_argmax())
        else:
            tok = self._sample_direct(temperature, top_p, top_k,
                                      presence_penalty, seen)
        yield tok, dict(cached_tokens=cached, mtp_spec=False, first=True)
        if constraint is not None:
            if constraint.done():
                info['json_done'] = True
                return
        elif tok in EOS_IDS:
            return
        seen.add(tok)
        count = 1
        with torch.no_grad():
            while count < max_tokens:
                if cancelled():
                    info['cancelled'] = True
                    return
                if constraint is not None and constraint.done():
                    info['json_done'] = True
                    return
                self.eng.pre_step(tok); self.eng.graph.replay(); torch.cuda.synchronize()
                if cancelled():
                    info['cancelled'] = True
                    return
                if constraint is not None:
                    tok = constraint.sample_token(self.eng.logits, temperature, top_p, top_k)
                    constraint.accept(tok)
                elif temperature <= 0:
                    tok = int(self.eng.get_argmax())
                else:
                    tok = self._sample_direct(temperature, top_p, top_k,
                                              presence_penalty, seen)
                count += 1
                yield tok, dict(cached_tokens=cached, mtp_spec=False)
                if constraint is not None:
                    if constraint.done():
                        info['json_done'] = True
                        return
                elif tok in EOS_IDS:
                    return
                seen.add(tok)

    def generate(self, req):
        ids, hist_len, initial_think, tools, mm, anchor_len = self._encode_chat_split(req)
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
        self._last_anchor_len = int(anchor_len)
        return (ids, hist_len, initial_think, tools, max_tokens, stream,
                (temperature, top_p, top_k, presence_penalty, seed), mm, anchor_len)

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
                    load_s=round(self.load_s, 3), mtp_error=self.mtp_error,
                    spec_mode=self.spec_mode, dflash2=bool(self.dflash2 is not None),
                    engram_offload=getattr(self.eng, 'engram_mode', None),
                    engram_offload_requested=getattr(self.eng, 'engram_offload_requested', None),
                    engram_mlocked=bool(getattr(self.eng, 'engram_mlocked', False)),
                    vision_cpu_offload=bool(self.vision_cpu_offload),
                    vision_offload_stats=(getattr(self.eng, 'vision', None).last_stats
                                          if self.vision_enabled and self.vision_cpu_offload and hasattr(getattr(self.eng, 'vision', None), 'last_stats') else {}),
                    vision_warmup_ms=round(self.vision_warmup_ms, 2),
                    served_requests=int(self.served_requests),
                    queued_requests=int(self.queued_requests),
                    cancelled_requests=int(self.cancelled_requests),
                    last_cancel_ms=round(float(self.last_cancel_ms), 3),
                    last_cancel_tokens=int(self.last_cancel_tokens),
                    last_cancel_steps=int(self.last_cancel_steps),
                    prefix_cache_anchor_hits=int(getattr(cache, 'anchor_hits', 0)) if cache is not None else 0,
                    prefix_cache_latest_hits=int(getattr(cache, 'latest_hits', 0)) if cache is not None else 0,
                    prefix_last_hit_kind=(getattr(cache, 'last_hit_kind', None) if cache is not None else None),
                    prefix_last_hit_tokens=(int(getattr(cache, 'last_hit_tokens', 0)) if cache is not None else 0),
                    prefix_slots=([(s.get('kind'), int(s['tokens'].shape[0])) for s in cache._slots]
                                  if cache is not None else []),
                    last_anchor_len=int(getattr(self, '_last_anchor_len', 0)),
                    prefix_cache_events=(cache.events[-6:] if cache is not None else []),
                    max_batch=int(getattr(self, 'max_batch', 1)),
                    batch_scheduler=(self.batcher.stats() if getattr(self, 'batcher', None) is not None else None),
                    last_finalize_error=getattr(self, '_last_finalize_error', None))

    def _request_slot(self):
        from contextlib import contextmanager
        @contextmanager
        def cm():
            with self.stats_lock:
                self.queued_requests += 1
            try:
                if getattr(self, 'batcher', None) is None:
                    with self.lock:
                        yield
                else:
                    yield
            finally:
                with self.stats_lock:
                    self.queued_requests = max(0, self.queued_requests - 1)
        return cm()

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
                    (ids, hist_len, initial_think, tools, max_tokens, stream,
                     params, mm, anchor_len) = server_self.generate(req)
                    temperature, top_p, top_k, presence_penalty, seed = params
                    parse_tools = bool(tools)
                    rf = req.get('response_format') if isinstance(req.get('response_format'), dict) else None
                    json_req = bool(rf and rf.get('type') in ('json_object', 'json_schema'))
                    constraint = JSONModeConstraint(server_self, rf) if json_req else None
                    cancel_event = threading.Event()
                    cid = 'chatcmpl-' + uuid.uuid4().hex[:24]
                    created = int(time.time())
                    model = str(req.get('model') or MODEL_ID)
                    info = {}
                    with server_self._request_slot():
                        gen = server_self._gen_tokens(ids, hist_len, max_tokens, temperature, top_p,
                                                      top_k, presence_penalty, seed, info,
                                                      bypass_cache=bypass_cache, mm=mm,
                                                      anchor_len=anchor_len, constraint=constraint,
                                                      cancel_event=cancel_event)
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
                            json_valid = None; json_error = None
                            if json_req:
                                if constraint is not None and constraint.done():
                                    ctxt = constraint.text()
                                    json_valid, _obj, json_error = validate_json_response(ctxt, rf)
                                    if json_valid:
                                        content = ctxt
                                else:
                                    json_valid, _obj, json_error = validate_json_response(content, rf)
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
                            wq = dict(ttft_s=round(first_t if first_t is not None else total_s, 6),
                                      total_s=round(total_s, 6),
                                      tok_s=round(comp_tokens / max(total_s, 1e-9), 3),
                                      mtp_spec=bool(mtp_spec), cached_tokens=cached_tokens)
                            if json_req:
                                wq['json_valid'] = bool(json_valid)
                                wq['json_error'] = json_error
                            resp = dict(id=cid, object='chat.completion', created=created, model=model,
                                        choices=[dict(index=0, message=msg, finish_reason=finish)],
                                        usage=usage, welq=wq)
                            if not info.get('cancelled'):
                                server_self._finalize_cache(ids)
                                with server_self.stats_lock:
                                    server_self.served_requests += 1
                            self._send_json(200, resp)
                            return
                        # streaming SSE
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.send_header('Cache-Control', 'no-cache')
                        self.send_header('Connection', 'keep-alive')
                        self.end_headers()
                        cancel_detect_t = [None]
                        def send_chunk(delta, finish=None):
                            if cancel_event.is_set():
                                raise _ClientGone()
                            obj = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                       choices=[dict(index=0, delta=delta, finish_reason=finish)])
                            data = ('data: ' + json.dumps(obj, ensure_ascii=False) + '\n\n').encode('utf-8')
                            try:
                                import socket as _socket, select as _select
                                rd, _, _ = _select.select([self.connection], [], [], 0)
                                if rd:
                                    try:
                                        peek = self.connection.recv(1, _socket.MSG_PEEK | _socket.MSG_DONTWAIT)
                                        if peek == b'':
                                            cancel_detect_t[0] = time.perf_counter()
                                            cancel_event.set()
                                            raise _ClientGone()
                                    except _ClientGone:
                                        raise
                                    except Exception:
                                        pass
                                self.wfile.write(data); self.wfile.flush()
                            except _ClientGone:
                                raise
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                cancel_detect_t[0] = time.perf_counter()
                                cancel_event.set()
                                raise _ClientGone()
                        raw_toks = []; out_ids = []; first_t = None; cached_tokens = 0
                        mtp_spec = False
                        parser_call_ids = []
                        prev_r = ''; prev_c = ''; emitted_calls = 0
                        all_calls = []

                        def process_text(final=False):
                            nonlocal prev_r, prev_c, emitted_calls, all_calls
                            if not out_ids:
                                return
                            # Fast exact tiktoken decode (same bytes/token mapping as
                            # tok.decode with skip_special_tokens=False, ~25x faster).
                            mdec = getattr(server_self.tok, 'model', None)
                            full = (mdec.decode(out_ids) if mdec is not None and hasattr(mdec, 'decode')
                                    else server_self.tok.decode(out_ids, skip_special_tokens=False))
                            if not final:
                                while full.endswith('\ufffd'):
                                    full = full[:-1]
                            if (not parse_tools and not initial_think
                                    and '<think>' not in full and '</think>' not in full
                                    and '<|' not in full):
                                # Plain content fast path: identical to _scan_output for tag-free text.
                                r = ''
                                c = full
                                calls = []
                                if c.startswith(prev_c):
                                    delta = c[len(prev_c):]
                                    if delta:
                                        send_chunk(dict(content=delta))
                                        prev_c = c
                                else:
                                    r, c, calls = _scan_output(full, initial_think, parse_tools,
                                                               parser_call_ids, final)
                                    if c.startswith(prev_c):
                                        delta = c[len(prev_c):]
                                        if delta:
                                            send_chunk(dict(content=delta))
                                            prev_c = c
                                prev_r = ''
                                all_calls = []
                                return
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

                        try:
                            send_chunk(dict(role='assistant', content=''))
                            for tok, meta in gen:
                                if cancel_event.is_set():
                                    raise _ClientGone()
                                if first_t is None:
                                    first_t = time.perf_counter() - t_start
                                    cached_tokens = int(meta.get('cached_tokens', 0))
                                    mtp_spec = bool(meta.get('mtp_spec', False))
                                t = int(tok); raw_toks.append(t)
                                if t not in EOS_IDS:
                                    out_ids.append(t)
                                    process_text(final=False)
                            if cancel_event.is_set():
                                raise _ClientGone()
                            process_text(final=True)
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
                            wq = dict(ttft_s=round(first_t if first_t is not None else 0.0, 6),
                                      total_s=round(total_s, 6),
                                      tok_s=round(comp_tokens / max(total_s, 1e-9), 3),
                                      mtp_spec=bool(mtp_spec), cached_tokens=cached_tokens)
                            if json_req:
                                if constraint is not None and constraint.done():
                                    jok, _o, jerr = validate_json_response(constraint.text(), rf)
                                else:
                                    jok, _o, jerr = validate_json_response(
                                        server_self.tok.decode(out_ids, skip_special_tokens=False), rf)
                                wq['json_valid'] = bool(jok); wq['json_error'] = jerr
                            done = dict(id=cid, object='chat.completion.chunk', created=created, model=model,
                                        choices=[], usage=usage, welq=wq)
                            self.wfile.write(('data: ' + json.dumps(done, ensure_ascii=False) + '\n\n').encode('utf-8'))
                            self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
                            server_self._finalize_cache(ids)
                            with server_self.stats_lock:
                                server_self.served_requests += 1
                        except _ClientGone:
                            cancel_event.set()
                            try:
                                gen.close()
                            except Exception:
                                pass
                            dt_ms = ((time.perf_counter() - cancel_detect_t[0]) * 1000.0
                                     if cancel_detect_t[0] is not None else 0.0)
                            with server_self.stats_lock:
                                server_self.cancelled_requests += 1
                                server_self.last_cancel_ms = dt_ms
                                server_self.last_cancel_tokens = len(raw_toks)
                                server_self.last_cancel_steps = 0
                                server_self.served_requests += 1
                            return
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
    argv = list(sys.argv[1:] if argv is None else argv)
    _ck = None
    for _i, _a in enumerate(argv):
        if _a == '--checkpoint' and _i + 1 < len(argv):
            _ck = argv[_i + 1]
        elif _a.startswith('--checkpoint='):
            _ck = _a.split('=', 1)[1]
    if _ck and Path(_ck).exists():
        try:
            from welq.models.registry import detect_model_family
            if detect_model_family(_ck) == 'nemotron_h':
                from welq.engine.nemotron_cli import serve_main
                return serve_main(argv)
            if detect_model_family(_ck) in ('sage_a15', 'qwen3_5_moe'):
                from welq.engine.sage_server import sage_serve_main
                return sage_serve_main(argv)
        except Exception:
            pass
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps()
    ap = argparse.ArgumentParser(prog='python -m welq.server', description='OpenAI-compatible WELQ Qwen4 server')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--kv-vram-fraction', type=float, default=1.0)
    ap.add_argument('--qsa-indexer-dtype', choices=['fp32', 'bf16', 'fp8'], default='fp32')
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8', 'int4'], default='bf16')
    ap.add_argument('--vision', action='store_true', help='Enable shared Qwen4 vision tower for image_url inputs')
    ap.add_argument('--vision-path', default=None, help='Path to shared vision_welq.pt/.safetensors')
    ap.add_argument('--vision-cpu-offload', action='store_true', help='Keep vision tower in pinned host RAM and stage to GPU only during image encode')
    ap.add_argument('--grammar', action='store_true', help='Enable llguidance grammar enforcement (NemoChonk default when request omits response_format)')
    ap.add_argument('--vision-weights', default=None, help='Safetensors NemoChonk vision weights for elastic GPU vision')
    ap.add_argument('--lookup', action='store_true', help='Enable Lookup suffix hooks (legacy shorthand for NemoChonk --spec-mode lookup)')
    ap.add_argument('--chunk-size', '--prefill-chunk', dest='chunk_size', type=int, default=256)
    ap.add_argument('--mtp', action='store_true', help='Enable native MTP speculative decoding')
    ap.add_argument('--mtp-path', default=None,
                    help='Packed MTP checkpoint (default: $WELQ_MTP_PATH or ./mtp_welq.pt)')
    ap.add_argument('--draft-k', type=int, default=2, choices=[1, 2, 3, 4, 5])
    ap.add_argument('--mtp-kmax', type=int, default=5, choices=[1, 2, 3, 4, 5],
                    help='Confidence-gated maximum MTP drafts per step (default 5)')
    ap.add_argument('--mtp-conf-thresh', type=float, default=0.94,
                    help='Confidence-gated early-stop threshold (default 0.94)')
    ap.add_argument('--suffix-draft', action=argparse.BooleanOptionalAction, default=True,
                    help='Enable zero-VRAM prompt/history suffix-lookup hybrid drafter')
    ap.add_argument('--spec-mode',
                    choices=['mtp', 'dflash2', 'dmtp', 'dspine2', 'auto', 'dflash', 'lookup', 'off'],
                    default=None,
                    help='Speculative mode. Unified v1.0: auto (raw post-DFlash headroom <1.0 GiB -> lookup else dflash), dflash, lookup, off; Qwen legacy: mtp/dflash2/dmtp/dspine2')
    ap.add_argument('--dflash2', action='store_true', help='Shorthand for --spec-mode dflash2')
    ap.add_argument('--dflash2-path', default=None, help='DFlash-2 directory')
    ap.add_argument('--dflash2-quant', choices=['bf16', 'int8'], default='bf16')
    ap.add_argument('--dflash-path', default=None, help='NemoChonk frozen DFlash-2 directory override (default frozen exp153 DFlash-2)')
    ap.add_argument('--dspark-thresh', type=float, default=None,
                    help='DSpark cumulative confidence threshold')
    ap.add_argument('--dspine2-path', default=None,
                    help='Packed 4.0-bpw DSpine2 draft directory')
    ap.add_argument('--engram-offload', choices=['auto', 'ram', 'nvme'], default='auto')
    ap.add_argument('--engram-mlock', action='store_true')
    from welq.engine.offload.config import add_offload_args
    add_offload_args(ap)
    ap.add_argument('--default-max-tokens', type=int, default=512)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=True,
                    help='Default thinking mode (can be overridden per request with enable_thinking / reasoning_effort)')
    ap.add_argument('--prefix-cache', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--cache-slots', type=int, default=2, choices=[1, 2])
    ap.add_argument('--max-batch', type=int, default=1, choices=[1, 2, 3, 4],
                    help='Continuous-batching slot capacity (1 = single-stream only; 2..4 enables multi-slot batching)')
    args = ap.parse_args(argv)
    from welq.models.registry import detect_model_family
    if detect_model_family(args.checkpoint) == 'muse_glimmer_dense':
        from welq.engine.muse_server import run_muse_server
        return run_muse_server(args)
    if detect_model_family(args.checkpoint) == 'nemochonk':
        if getattr(args, 'spec_mode', None) is None:
            args.spec_mode = 'lookup' if getattr(args, 'lookup', False) else 'auto'
        from welq.engine.nemochonk_server import run_nemochonk_server
        return run_nemochonk_server(args)
    srv = WELQServer(args)
    srv.run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
