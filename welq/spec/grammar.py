"""Exact grammar-constrained decoding core backed by ``llguidance`` (1.9.1+).

Zero-pickle, engine-agnostic, CPU-only grammar state tracking.  ``llguidance`` and
``torch`` are optional at import time: importing :mod:`welq.spec.grammar` never
fails when ``llguidance`` is missing, and disabled sessions have an O(1) fast path
returning ``None`` masks (``None`` always means *unconstrained: do not mask*).

Vocabulary / tokenizer
----------------------
NemoChonk's Mistral/tekken vocabulary has **262,144** tokens (``len(tok) ==
tok.vocab_size == config.vocab_size == engine VOCAB == 262144``; not 131,072).
For fast HuggingFace tokenizers we build ``llguidance.LLTokenizer`` via
``llguidance.hf.from_tokenizer`` (Rust ``tokenizers`` backend; canonical token-id
ordering and exact byte mapping).  A directory path is *not* accepted by
``LLTokenizer(str)`` directly (it expects the ``tokenizer.json`` file); we load HF
``AutoTokenizer`` for directory paths.  We also accept a precomputed
``token_bytes: Sequence[bytes]`` list via ``TokenizerWrapper`` with a longest-match
adapter.  Raw per-token byte lists are cached **in memory only**.

Mask conventions and exactness math
-----------------------------------
Grammar defines allowed next-token sets ``A(x_<t)``.  Constrained greedy picks
``argmax`` of logits with every ``i not in A(x_<t)`` set to ``-inf``.  Constrained
sampling draws from ``softmax`` of the same masked logits (i.e. the target
distribution ``p`` renormalized on ``A``).  Applying ``-inf`` *before* temperature
scaling, top-k, top-p, and min-p filtering is exact.

For speculative decoding (Leviathan/Chen rejection sampling) exactness w.r.t. the
grammar-masked target ``p`` holds for ANY draft proposal ``q`` provided:
  1. target logits at verify row ``r`` are masked with ``A`` at grammar state after
     ``verify_inputs[:r+1]`` *before* sampling/argmax or acceptance tests, and
  2. drafts outside ``A`` are simply dropped before verify by truncating to the
     grammar-valid leading draft prefix ``drafts[:k]``.  Suffix positions are
     never proposed; bonus/residual draws at the truncation position use the
     grammar-masked ``p_k`` and the exact residual ``(p - q)_+`` for distributional
     proposals (or point-mass residual with ``d`` zeroed for lookup proposals).
     Never mask a point-mass lookup proposal ``q`` itself (zeroing its point mass
     breaks ``p/q``); ``q`` is already grammar-valid after draft truncation.

Call sequence for NemoChonk's pending-token convention (``inputs = [pending] +
drafts``, ``rows = verify_tokens(inputs)`` where ``rows[r]`` predicts the token
after ``inputs[r]``)::

    plan = gs.speculative_plan(drafts, pending=pending)
    inputs = plan['verify_inputs']        # [pending] + truncated valid drafts
    rows = eng.verify_tokens(inputs, pos0, ...)
    # greedy: mask each rows[r] with plan['row_masks'][r] (or gs.apply_row_masks)
    # then run normal accept loop; emitted = inputs[:P], bonus = targ[P-1]
    gs.commit_tokens(inputs[:P])          # commit ONLY emitted tokens, NOT bonus!
    # bonus becomes next round's pending token (sampled from already-masked row)

Stateless/single-token K=0 loop::

    logits = ...                          # [V] next-token logits
    gs.apply_mask(logits)                 # in-place -inf on disallowed ids
    nxt = int(torch.argmax(logits).item()) # or filtered multinomial on logits
    gs.commit_tokens([nxt])               # handles [THINK]/[/THINK]/[ARGS]/EOS
    if nxt in gs.eos_token_ids: break

Modes (``initial_mode``)
------------------------
* ``'active'`` (default): grammar constrained from token 0; all non-special JSON
  tokens only (use for plain JSON / non-thinking constrained decoding).
* ``'think'``: unconstrained (``None`` mask) until ``[/THINK]`` or ``[ARGS]``;
  optional leading ``[THINK]`` is also consumed as a control token.  On
  ``[/THINK]`` switches to ``'active'`` (or ``'pre_args'`` when ``tool_args=True``).
* ``'pre_args'``: unconstrained tool header/name until ``[ARGS]``; immediately
  after ``[ARGS]`` switches to ``'active'`` (fresh JSON-args matcher).
* ``'auto'``: mask is union of grammar-allowed start tokens and ``[THINK]``/``[ARGS]``
  special tokens, so model either starts JSON immediately or enters ``[THINK]``.

Control marker tokens themselves (``[THINK]``, ``[/THINK]``, ``[ARGS]``) are NEVER
fed into the JSON matcher — they only switch mode state.  Prompt tokens are never
fed into the matcher either; pass ``initial_mode`` (or derive from prompt tail).

llguidance 1.9.1 pitfalls handled here
--------------------------------------
* ``LLMatcher.consume_token(invalid_id)`` permanently poisons the matcher into
  ``is_error()==True`` and ``rollback()`` CANNOT clear that error.  This module
  checks the bitmask bit and uses ``try_consume_tokens`` on clones for tentative
  walks, so the live matcher never sees an invalid token.  ``snapshot``/``restore``
  uses ``LLMatcher.deep_copy()`` (~0.5 us) and ``rollback_to`` replays from a clean
  ``base_matcher.deep_copy()``.
* ``validate_tokens([eos])`` returns 0 even when EOS is allowed in the bitmask;
  EOS is checked via mask bits and tracked via ``_eos_emitted`` without feeding
  EOS into the byte parser.
* ``compute_bitmask()`` returns ``4*(V//32 + 1)`` bytes (32,772 B at V=262,144),
  whereas ``unsafe_compute_mask_ptr(ptr, nbytes)`` requires the EXACT byte count
  ``4*((V+31)//32)`` (32,768 B).  We preallocate exact int32 word buffers.
* Avoid ``llguidance.torch.apply_token_bitmask_inplace``: it is decorated with
  ``@torch.compile`` (inductor/triton compilation overhead, unwanted here) and
  ``allocate_token_bitmask`` requests pinned memory.  We unpack with numpy on CPU
  (zero-copy ``torch.from_numpy``) or int32 bit-shifts on the target device.
* Once a closed root JSON value completes, ``is_stopped()`` becomes True with
  ``stop_reason()=='NoExtension'`` and the bitmask allows ONLY EOS.  Stop on EOS.
"""
from __future__ import annotations

import copy
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # optional dependency: import of this module must never fail without it
    import llguidance as _lg
    try:
        from llguidance.hf import from_tokenizer as _hf_from_tokenizer
    except Exception:  # pragma: no cover - older llguidance layout
        _hf_from_tokenizer = None
except Exception:  # pragma: no cover - exercised in subprocess unit test
    _lg = None
    _hf_from_tokenizer = None

import numpy as np

__all__ = [
    'is_available', 'llguidance_version', 'GrammarConfig', 'parse_request_grammar',
    'grammar_from_request', 'get_lltokenizer', 'token_bytes_for_vocab',
    'packed_bitmask_to_tensor', 'apply_mask_to_logits', 'GrammarSession',
    'MODE_ACTIVE', 'MODE_THINK', 'MODE_PRE_ARGS', 'MODE_AUTO',
]

MODE_ACTIVE = 'active'
MODE_THINK = 'think'
MODE_PRE_ARGS = 'pre_args'
MODE_AUTO = 'auto'
_VALID_MODES = (MODE_ACTIVE, MODE_THINK, MODE_PRE_ARGS, MODE_AUTO)

_JSON_OBJECT_SCHEMA: Dict[str, Any] = {'type': 'object'}
_ANY_JSON_SCHEMA: Dict[str, Any] = {}

_CACHE_LOCK = threading.Lock()
_LTOK_CACHE: 'OrderedDict[Any, Tuple[Any, int]]' = OrderedDict()
_TOKEN_BYTES_CACHE: Dict[Any, List[bytes]] = {}
_GRAMMAR_CACHE: 'OrderedDict[str, str]' = OrderedDict()
_SHIFT_CACHE: Dict[Any, Any] = {}

# NemoChonk (Mistral v15) special token ids, used only as fallback if lookup fails.
_DEFAULT_TAG_IDS = {
    'think_open': 34, 'think_close': 35, 'args': 32, 'tool_calls': 9,
}
_TAG_TEXT = {
    'think_open': '[THINK]', 'think_close': '[/THINK]',
    'args': '[ARGS]', 'tool_calls': '[TOOL_CALLS]',
}


def is_available() -> bool:
    """Return True iff ``llguidance`` and its HF helper backend are importable."""
    return _lg is not None and hasattr(_lg, 'LLMatcher')


def llguidance_version() -> Optional[str]:
    """Return installed llguidance version string, or None when unavailable."""
    return getattr(_lg, '__version__', None) if is_available() else None


def _torch():
    import torch
    return torch


def _require_llguidance() -> Any:
    if not is_available():
        raise RuntimeError(
            'llguidance is not installed/available; grammar decoding requires llguidance>=1.9')
    return _lg


# ---------------------------------------------------------------------------
# Schema / request parsing
# ---------------------------------------------------------------------------

def _close_additional_properties(node: Any) -> Any:
    """Deep-copied schema with ``additionalProperties: false`` on open objects."""
    if isinstance(node, list):
        return [_close_additional_properties(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: _close_additional_properties(v) for k, v in node.items()}
    is_obj = (out.get('type') == 'object' or 'properties' in out
              or (isinstance(out.get('type'), list) and 'object' in out['type']))
    if is_obj and 'additionalProperties' not in out:
        out['additionalProperties'] = False
    return out


def _extract_response_schema(response_format: Any) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Return ``(kind, schema)`` for OpenAI response_format dict."""
    if not isinstance(response_format, dict):
        return None, None
    rtype = response_format.get('type')
    if rtype == 'json_object':
        return 'json_object', dict(_JSON_OBJECT_SCHEMA)
    if rtype == 'json_schema':
        js = response_format.get('json_schema')
        schema = None
        if isinstance(js, dict) and isinstance(js.get('schema'), dict):
            schema = js['schema']  # nested OpenAI form
        elif isinstance(response_format.get('schema'), dict):
            schema = response_format['schema']
        elif isinstance(js, dict) and ('type' in js or 'properties' in js or 'anyOf' in js):
            schema = js  # flat json_schema={type: ...} form
        elif isinstance(response_format.get('json_schema'), dict):
            schema = response_format['json_schema']
        if isinstance(schema, dict):
            return 'json_schema', copy.deepcopy(schema)
        raise ValueError('json_schema response_format missing schema object')
    # Flat schema dict passed directly as response_format (has type object etc. but not json_*)
    if rtype in ('object', 'array', 'string', 'integer', 'number', 'boolean') or 'properties' in response_format:
        return 'json_schema', copy.deepcopy(response_format)
    return None, None


def _normalize_tool_fn(tool: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(tool, dict):
        return None
    fn = tool.get('function') if isinstance(tool.get('function'), dict) else tool
    name = fn.get('name')
    if not isinstance(name, str) or not name:
        return None
    params = fn.get('parameters')
    if not isinstance(params, dict):
        params = fn.get('input_schema') if isinstance(fn.get('input_schema'), dict) else {}
    params = copy.deepcopy(params)
    if not params:
        params = {'type': 'object'}
    return {'name': name, 'parameters': params, 'strict': bool(fn.get('strict', False))}


def _extract_tools(tools: Any, tool_choice: Any) -> List[Dict[str, Any]]:
    fns = [x for x in (_normalize_tool_fn(t) for t in (tools or [])) if x is not None]
    if not fns:
        return []
    if isinstance(tool_choice, dict):
        fname = tool_choice.get('name')
        if isinstance(tool_choice.get('function'), dict):
            fname = tool_choice['function'].get('name', fname)
        if fname:
            sel = [f for f in fns if f['name'] == fname]
            return sel
    elif isinstance(tool_choice, str) and tool_choice not in ('auto', 'none', 'required'):
        sel = [f for f in fns if f['name'] == tool_choice]
        if sel:
            return sel
    return fns


def _compile_json_grammar_text(schema: Dict[str, Any]) -> str:
    lg = _require_llguidance()
    key = json.dumps(schema, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    with _CACHE_LOCK:
        hit = _GRAMMAR_CACHE.get(key)
        if hit is not None:
            _GRAMMAR_CACHE.move_to_end(key)
            return hit
    text = lg.LLMatcher.grammar_from_json_schema(key)
    with _CACHE_LOCK:
        _GRAMMAR_CACHE[key] = text
        while len(_GRAMMAR_CACHE) > 256:
            _GRAMMAR_CACHE.popitem(last=False)
    return text


@dataclass(frozen=True)
class GrammarConfig:
    """Serializable grammar specification.

    ``grammar`` holds precompiled llguidance grammar text when present; otherwise
    it is compiled lazily from ``schema`` (or ``lark``) when a session is created.
    ``to_dict()`` produces the dict returned by :func:`parse_request_grammar`.
    """
    kind: str = 'json_schema'           # json_object | json_schema | tool_args | lark | grammar
    schema: Optional[Dict[str, Any]] = None
    lark: Optional[str] = None
    grammar: Optional[str] = None
    initial_mode: str = MODE_ACTIVE
    strict: bool = False                # close unspecified additionalProperties
    tool_args: bool = False             # after [/THINK] go to pre_args until [ARGS]
    repeat_tool_args: bool = False
    enabled: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.initial_mode not in _VALID_MODES:
            raise ValueError(f'invalid initial_mode {self.initial_mode!r}; expected one of {_VALID_MODES}')

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            'enabled': bool(self.enabled),
            'kind': self.kind,
            'initial_mode': self.initial_mode,
            'strict': bool(self.strict),
            'tool_args': bool(self.tool_args),
            'repeat_tool_args': bool(self.repeat_tool_args),
        }
        if self.schema is not None:
            d['schema'] = copy.deepcopy(self.schema)
        if self.lark is not None:
            d['lark'] = self.lark
        if self.grammar is not None:
            d['grammar'] = self.grammar
        d.update(self.extra)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'GrammarConfig':
        known = {'enabled', 'kind', 'schema', 'lark', 'grammar', 'initial_mode',
                 'strict', 'tool_args', 'repeat_tool_args'}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(
            kind=str(d.get('kind', 'json_schema')),
            schema=copy.deepcopy(d.get('schema')) if isinstance(d.get('schema'), dict) else None,
            lark=d.get('lark'), grammar=d.get('grammar'),
            initial_mode=str(d.get('initial_mode', MODE_ACTIVE)),
            strict=bool(d.get('strict', False)),
            tool_args=bool(d.get('tool_args', False)),
            repeat_tool_args=bool(d.get('repeat_tool_args', False)),
            enabled=bool(d.get('enabled', True)), extra=extra,
        )


def parse_request_grammar(
    response_format=None,
    tools=None,
    tool_choice=None,
    grammar_mode=None,
    *,
    strict=None,
    initial_mode=MODE_ACTIVE,
    grammar_flag=None,
    think_mode=None,
) -> Optional[Dict[str, Any]]:
    """Parse OpenAI request fields into a grammar spec dict (or ``None`` to disable).

    Positional signature matches the request parser contract.  Extra keyword-only
    controls:
      * ``strict``: close unspecified ``additionalProperties`` (default False for
        explicit response_format schemas, True for strict tool args).
      * ``initial_mode``: ``'active'`` (default), ``'think'``, ``'pre_args'``,
        ``'auto'``.  Use ``'think'`` for NemoChonk chat prompts that end at
        ``[/INST]`` so reasoning is unconstrained until ``[/THINK]``/``[ARGS]``.
      * ``grammar_flag``: optional per-request ``grammar`` bool flag (or CLI
        ``--grammar`` flag); ``True`` enables strict tool args when tools exist.
      * ``think_mode``: bool convenience override — True -> ``'think'``, False ->
        ``'active'``.

    ``grammar_mode`` values: None/'auto' (derive from response_format/tools),
    'off'/'none'/False (return None), 'json_object', 'json' (any JSON value),
    'tools'/'strict_tools'/'tool_args'/True/'on' (strict tool args schema),
    'lark:<grammar text>', or a raw JSON Schema dict.
    """
    if grammar_mode in (False, 'off', 'none', 'OFF', 'NONE') or grammar_flag is False:
        return None
    if think_mode is True:
        initial_mode = MODE_THINK
    elif think_mode is False:
        initial_mode = MODE_ACTIVE

    kind: Optional[str] = None
    schema: Optional[Dict[str, Any]] = None
    lark_text: Optional[str] = None
    tool_args = False
    is_strict = bool(strict) if strict is not None else False

    # 1. response_format (OpenAI structured outputs) has highest precedence.
    r_kind, r_schema = _extract_response_schema(response_format)
    if r_kind is not None:
        kind, schema = r_kind, r_schema
        if strict is None:
            is_strict = False  # respect schema's own additionalProperties by default
    elif isinstance(grammar_mode, dict):
        kind, schema = 'json_schema', copy.deepcopy(grammar_mode)
    elif isinstance(grammar_mode, str) and grammar_mode.startswith('lark:'):
        kind, lark_text = 'lark', grammar_mode[5:]
    else:
        want_json_obj = (grammar_mode == 'json_object')
        want_any_json = (grammar_mode == 'json')
        force_tools = (
            grammar_mode in ('tools', 'strict_tools', 'tool_args', True, 'on', 'grammar')
            or grammar_flag is True
        )
        if want_json_obj:
            kind, schema = 'json_object', dict(_JSON_OBJECT_SCHEMA)
        elif want_any_json:
            kind, schema = 'json_schema', dict(_ANY_JSON_SCHEMA)
        else:
            selected = _extract_tools(tools, tool_choice)
            tc_active = (
                tool_choice not in (None, 'none')
                and (tool_choice != 'auto' or force_tools or grammar_flag is True)
            )
            auto_tools = (
                tool_choice is None and strict is True and tools is not None
            )
            if selected and (force_tools or (tc_active and tool_choice != 'auto') or auto_tools
                             or (grammar_mode == 'auto' and grammar_flag is True)):
                tool_args = True
                kind = 'tool_args'
                schemas = []
                seen = set()
                for f in selected:
                    p = f['parameters']
                    if is_strict or f['strict'] or strict is None:
                        p = _close_additional_properties(p)
                    pk = json.dumps(p, sort_keys=True)
                    if pk not in seen:
                        seen.add(pk)
                        schemas.append(p)
                schema = schemas[0] if len(schemas) == 1 else {'anyOf': schemas}
                is_strict = True if strict is None else bool(strict)
                if initial_mode == MODE_ACTIVE and strict is None:
                    # Direct args-only sessions default to active JSON after [ARGS];
                    # caller wanting unconstrained tool name before [ARGS] uses pre_args.
                    pass
            elif tool_choice == 'none':
                return None
            elif grammar_flag is True or grammar_mode in (True, 'on', 'grammar'):
                # --grammar with no matching tool schema: fall back to JSON object.
                kind, schema = 'json_object', dict(_JSON_OBJECT_SCHEMA)
            else:
                return None

    if schema is not None and is_strict and kind != 'json_object':
        schema = _close_additional_properties(schema)
    if tool_args and initial_mode == MODE_THINK:
        imode = MODE_THINK  # [/THINK] -> pre_args handled by tool_args flag
    else:
        imode = initial_mode
    return GrammarConfig(
        kind=kind or 'json_schema', schema=schema, lark=lark_text,
        initial_mode=imode, strict=is_strict, tool_args=tool_args,
    ).to_dict()


def grammar_from_request(req: Dict[str, Any], grammar_flag: bool = False,
                         *, initial_mode: str = MODE_ACTIVE) -> Optional[Dict[str, Any]]:
    """Convenience wrapper extracting fields from an OpenAI chat request dict.

    Honors per-request ``req['grammar']`` boolean (or ``req['grammar_mode']``) and
    server-level ``--grammar`` CLI flag ``grammar_flag=True``.
    """
    if not isinstance(req, dict):
        return None
    gm = req.get('grammar_mode')
    if gm is None and 'grammar' in req:
        gflag = req.get('grammar')
        if gflag in (False, 'off', 'none'):
            return None
        gm = gflag  # True -> strict tools / json_object fallback
    return parse_request_grammar(
        response_format=req.get('response_format'),
        tools=req.get('tools'),
        tool_choice=req.get('tool_choice'),
        grammar_mode=gm,
        initial_mode=req.get('grammar_initial_mode', initial_mode),
        grammar_flag=True if grammar_flag and gm is None else None,
    )


# ---------------------------------------------------------------------------
# Tokenizer -> LLTokenizer and token byte sequences
# ---------------------------------------------------------------------------

class _TokenBytesAdapter:
    """Adapter exposing ``.tokens``/ids for ``llguidance.TokenizerWrapper``."""

    def __init__(self, token_bytes: Sequence[bytes], eos_id: int,
                 special_ids: Sequence[int]):
        self.tokens = [bytes(b) for b in token_bytes]
        self.eos_token_id = int(eos_id)
        self.bos_token_id = None
        self.special_token_ids = [int(i) for i in special_ids]
        self._by_bytes: Dict[bytes, int] = {}
        for i, b in enumerate(self.tokens):
            if b and b not in self._by_bytes:
                self._by_bytes[b] = i
        self._max_len = min(128, max((len(b) for b in self.tokens), default=1))

    def __call__(self, data: Any) -> List[int]:
        b = data.encode('utf-8') if isinstance(data, str) else bytes(data)
        out: List[int] = []
        i, n = 0, len(b)
        while i < n:
            found = None
            hi = min(self._max_len, n - i)
            for ln in range(hi, 0, -1):
                tid = self._by_bytes.get(b[i:i + ln])
                if tid is not None:
                    found = (tid, ln)
                    break
            if found is None:
                i += 1
            else:
                out.append(found[0])
                i += found[1]
        return out


def _slices_for(lg: Any, slices: Any) -> Any:
    if slices == 'json':
        return lg.LLTokenizer.json_slices()
    if slices == 'general':
        return lg.LLTokenizer.general_slices()
    if slices in (None, False):
        return []
    return slices


def _eos_list(eos_token: Any) -> List[int]:
    if eos_token is None:
        return [2]
    if isinstance(eos_token, (list, tuple)):
        return [int(x) for x in eos_token]
    return [int(eos_token)]


def _cache_key_for_tokenizer(tokenizer: Any, vocab_size: int, eos_list: Sequence[int],
                             slices: Any) -> Any:
    sk = json.dumps(slices) if isinstance(slices, list) else str(slices)
    if isinstance(tokenizer, str):
        return ('path', tokenizer, int(vocab_size), tuple(eos_list), sk)
    name = getattr(tokenizer, 'name_or_path', None)
    init_kw = getattr(tokenizer, 'init_kwargs', None)
    if not name and isinstance(init_kw, dict):
        name = init_kw.get('name_or_path')
    return ('hf', name or id(tokenizer), int(vocab_size), tuple(eos_list), sk)


def get_lltokenizer(tokenizer=None, *, token_bytes: Optional[Sequence[bytes]] = None,
                    vocab_size: Optional[int] = None, eos_token=None,
                    slices: Any = 'json'):
    """Build and cache ``llguidance.LLTokenizer`` for HF tokenizer, path, or bytes.

    Returns ``lltok`` (``.vocab_size`` is the llguidance vocabulary size).
    ``vocab_size`` may exceed the tokenizer's vocabulary (extra bits mask to 0) but
    cannot be smaller than the underlying tokenizer vocabulary for LLTokenizer.
    """
    lg = _require_llguidance()
    if tokenizer is None and token_bytes is None:
        raise ValueError('tokenizer or token_bytes is required')
    if token_bytes is not None:
        n_real = len(token_bytes)
        n_vocab = int(vocab_size or n_real)
        eos_ids = _eos_list(eos_token if eos_token is not None else 2)
        key = ('bytes', id(token_bytes), n_vocab, tuple(eos_ids), str(slices))
        # For persistent byte lists reuse across calls keyed by content length+few samples
        key = ('bytes', n_vocab, tuple(eos_ids), str(slices), len(token_bytes),
               hash(bytes(token_bytes[0]) if n_real else b''),
               hash(bytes(token_bytes[min(3745, n_real - 1)])) if n_real else 0)
        with _CACHE_LOCK:
            hit = _LTOK_CACHE.get(key)
            if hit is not None:
                return hit[0]
        special_ids = [int(i) for i, b in enumerate(token_bytes)
                       if bytes(b) in (b'<unk>', b'<s>', b'</s>', b'<pad>',
                                       b'[THINK]', b'[/THINK]', b'[ARGS]', b'[TOOL_CALLS]')]
        eos_id = eos_ids[0]
        adapter = _TokenBytesAdapter(token_bytes, eos_id, special_ids)
        wrapper = lg.TokenizerWrapper(adapter)
        lltok = lg.LLTokenizer(wrapper, n_vocab=n_vocab, eos_token=eos_ids,
                               slices=_slices_for(lg, slices))
        with _CACHE_LOCK:
            _LTOK_CACHE[key] = (lltok, n_vocab)
        return lltok

    if isinstance(tokenizer, (str, bytes)):
        path = str(tokenizer)
        key = _cache_key_for_tokenizer(path, vocab_size or 0, _eos_list(eos_token), slices)
        with _CACHE_LOCK:
            hit = _LTOK_CACHE.get(key)
            if hit is not None:
                return hit[0]
        if path.endswith('.json'):
            lltok = lg.LLTokenizer(path, n_vocab=vocab_size,
                                   eos_token=_eos_list(eos_token) if eos_token is not None else None,
                                   slices=_slices_for(lg, slices))
            n_vocab = int(lltok.vocab_size)
        else:
            hf = _load_hf_tokenizer(path)
            lltok = get_lltokenizer(hf, vocab_size=vocab_size, eos_token=eos_token, slices=slices)
            n_vocab = int(lltok.vocab_size)
        with _CACHE_LOCK:
            _LTOK_CACHE[key] = (lltok, n_vocab)
        return lltok

    # HuggingFace tokenizer object
    n_tok = int(getattr(tokenizer, 'vocab_size', 0) or len(tokenizer))
    n_vocab = int(vocab_size or n_tok)
    eos_ids = _eos_list(eos_token if eos_token is not None else getattr(tokenizer, 'eos_token_id', 2))
    key = _cache_key_for_tokenizer(tokenizer, n_vocab, eos_ids, slices)
    with _CACHE_LOCK:
        hit = _LTOK_CACHE.get(key)
        if hit is not None:
            return hit[0]
    lltok = None
    if _hf_from_tokenizer is not None and getattr(tokenizer, 'is_fast', False):
        try:
            lltok = _hf_from_tokenizer(tokenizer, n_vocab=n_vocab,
                                       eos_token=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                                       slices=_slices_for(lg, slices))
        except Exception:
            lltok = None
    if lltok is None:
        backend = getattr(tokenizer, 'backend_tokenizer', None)
        if backend is not None:
            lltok = lg.LLTokenizer(backend.to_str(), n_vocab=n_vocab, eos_token=eos_ids,
                                   slices=_slices_for(lg, slices))
        elif token_bytes is not None:
            return get_lltokenizer(None, token_bytes=token_bytes, vocab_size=n_vocab,
                                   eos_token=eos_ids, slices=slices)
        else:
            raise ValueError('tokenizer must be a fast HF tokenizer, path, or supply token_bytes')
    with _CACHE_LOCK:
        _LTOK_CACHE[key] = (lltok, n_vocab)
        while len(_LTOK_CACHE) > 8:
            _LTOK_CACHE.popitem(last=False)
    return lltok


def _load_hf_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def token_bytes_for_vocab(tokenizer=None, *, lltok=None, vocab_size=None) -> List[bytes]:
    """Raw byte sequence for every token id ``0..n-1`` (in-memory cache only).

    Uses ``lltok.decode_bytes([id])`` which maps byte-level BPE symbols (like ``Ġ``)
    back to their exact raw byte values — never use stringified vocab tokens.
    """
    if lltok is None:
        lltok = get_lltokenizer(tokenizer, vocab_size=vocab_size)
    n = int(vocab_size or lltok.vocab_size)
    key = (id(lltok), n)
    with _CACHE_LOCK:
        hit = _TOKEN_BYTES_CACHE.get(key)
        if hit is not None:
            return list(hit)
    tb = [lltok.decode_bytes([i]) for i in range(n)]
    with _CACHE_LOCK:
        _TOKEN_BYTES_CACHE[key] = tb
        while len(_TOKEN_BYTES_CACHE) > 8:
            _TOKEN_BYTES_CACHE.popitem(next(iter(_TOKEN_BYTES_CACHE)))
    return list(tb)


# ---------------------------------------------------------------------------
# Mask packing / tensor conversion helpers (no torch.compile)
# ---------------------------------------------------------------------------

def _packed_np_to_bool(packed: np.ndarray, vocab_size: int) -> np.ndarray:
    u8 = np.ascontiguousarray(packed, dtype=np.int32).view(np.uint8)
    return np.unpackbits(u8, bitorder='little')[:vocab_size].astype(bool, copy=False)


def _shifts_for(device: Any) -> Any:
    torch = _torch()
    dev_key = str(device)
    sh = _SHIFT_CACHE.get(dev_key)
    if sh is None or sh.device != torch.device(device):
        sh = torch.arange(32, dtype=torch.int32, device=device)
        _SHIFT_CACHE[dev_key] = sh
    return sh


def packed_bitmask_to_tensor(packed: Any, vocab_size: Optional[int] = None,
                             device: Any = None, dtype: Any = None):
    """Convert packed 32-bit int32 bitmask to a boolean tensor ``[vocab_size]``.

    ``packed`` may be a 1D int32 torch tensor, numpy int32 array, or packed bytes
    (from ``LLMatcher.compute_bitmask()``).  CPU conversion uses ``np.unpackbits``
    (zero-copy torch wrap); non-CPU targets transfer compact int32 words first and
    unpack on device with bit shifts (no torch.compile).
    """
    torch = _torch()
    if isinstance(packed, torch.Tensor):
        p_cpu = packed.detach().to(device='cpu', dtype=torch.int32).contiguous()
        n_words = int(p_cpu.numel())
        if vocab_size is None:
            vocab_size = n_words * 32
        dev = torch.device(device) if device is not None else p_cpu.device
        # Keep already-packed on target device if originally non-CPU? Prefer numpy for CPU.
        if dev.type != 'cpu':
            p_dev = packed.to(device=dev, dtype=torch.int32)
            if p_dev.dim() != 1:
                p_dev = p_dev.reshape(-1)
            sh = _shifts_for(dev)
            bits = ((p_dev.unsqueeze(-1) >> sh) & 1).reshape(-1)[:int(vocab_size)].bool()
            return bits.to(dtype=dtype) if dtype is not None else bits
        arr = p_cpu.numpy()
    elif isinstance(packed, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(packed, dtype=np.uint8).view(np.int32)
        n_words = int(arr.size)
        if vocab_size is None:
            vocab_size = n_words * 32
    else:
        arr = np.ascontiguousarray(packed, dtype=np.int32).reshape(-1)
        n_words = int(arr.size)
        if vocab_size is None:
            vocab_size = n_words * 32
    vocab_size = int(vocab_size)
    if arr.size * 32 < vocab_size:
        arr = np.concatenate([arr, np.zeros(vocab_size // 32 + 1 - arr.size, dtype=np.int32)])
    if device is not None and torch.device(device).type != 'cpu':
        t_packed = torch.from_numpy(arr).to(device=device)
        sh = _shifts_for(device)
        bits = ((t_packed.unsqueeze(-1) >> sh) & 1).reshape(-1)[:vocab_size].bool()
    else:
        bits = torch.from_numpy(_packed_np_to_bool(arr, vocab_size).copy())
    return bits.to(dtype=dtype) if dtype is not None else bits


def _mask_to_bool_tensor(mask: Any, vocab_size: int, device: Any = None):
    torch = _torch()
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor) and mask.dtype == torch.bool:
        m = mask.reshape(-1)[:vocab_size]
        return m.to(device=device) if device is not None else m
    if isinstance(mask, np.ndarray) and mask.dtype == np.bool_:
        return torch.from_numpy(mask[:vocab_size].copy()).to(device=device if device is not None else 'cpu')
    return packed_bitmask_to_tensor(mask, vocab_size=vocab_size, device=device)


def apply_mask_to_logits(logits: Any, mask: Any, inplace: bool = True):
    """Mask logits with ``-inf`` for disallowed tokens; ``mask=None`` is a no-op.

    ``mask`` may be a bool tensor/array, packed int32 tensor/array/bytes, or list
    of per-row masks (length M) for 2D logits ``[M, V]``.  Returns ``logits`` (or a
    masked copy when ``inplace=False``).  ``None`` mask returns immediately without
    touching ``logits`` or importing torch.
    """
    if mask is None:
        return logits
    torch = _torch()
    out = logits if inplace else logits.clone()
    v = int(out.shape[-1])
    if isinstance(mask, (list, tuple)):
        rows = []
        has_any = False
        for m in mask[:out.shape[0]]:
            if m is None:
                rows.append(torch.ones(v, dtype=torch.bool))
            else:
                bm = _mask_to_bool_tensor(m, v)
                rows.append(bm.cpu() if isinstance(bm, torch.Tensor) else bm)
                has_any = True
        if not has_any:
            return out
        m2d = torch.stack(rows, dim=0).to(device=out.device, non_blocking=True)
        return out.masked_fill_(~m2d, float('-inf'))
    bm = _mask_to_bool_tensor(mask, v, device=out.device)
    if bm is None:
        return out
    if bm.shape[0] < v:
        # Padded vocabulary beyond packed words: disallowed.
        pad = torch.zeros(v - bm.shape[0], dtype=torch.bool, device=out.device)
        bm = torch.cat([bm, pad], dim=0)
    return out.masked_fill_(~bm, float('-inf'))


# ---------------------------------------------------------------------------
# GrammarSession
# ---------------------------------------------------------------------------

@dataclass
class _SessionSnapshot:
    mode: str
    matcher: Any
    committed_len: int
    eos_emitted: bool
    matcher_fed: int


def _resolve_tag_id(tokenizer: Any, lltok: Any, key: str, override: Optional[int]) -> int:
    if override is not None:
        return int(override)
    text = _TAG_TEXT[key]
    if tokenizer is not None and hasattr(tokenizer, 'convert_tokens_to_ids'):
        try:
            tid = tokenizer.convert_tokens_to_ids(text)
            unk = getattr(tokenizer, 'unk_token_id', 0)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                if hasattr(tokenizer, 'convert_ids_to_tokens'):
                    if tokenizer.convert_ids_to_tokens(tid) != text:
                        return _DEFAULT_TAG_IDS[key]
                return int(tid)
        except Exception:
            pass
    default = _DEFAULT_TAG_IDS[key]
    try:
        if lltok.decode_bytes([default]) == text.encode('utf-8'):
            return default
    except Exception:
        pass
    return default


class GrammarSession:
    """Per-request stateful grammar session with exact snapshot/rollback.

    ``grammar`` may be a spec dict from :func:`parse_request_grammar`,
    :class:`GrammarConfig`, a raw JSON Schema dict, or precompiled llguidance/Lark
    grammar string.  ``tokenizer`` may be a HF tokenizer, checkpoint directory,
    ``tokenizer.json`` path, or omitted when ``token_bytes`` is supplied.

    When disabled (``grammar=None`` and no schema, or ``enabled=False``), all mask
    methods return ``None`` and ``commit_tokens`` is an O(1) no-op.
    """

    def __init__(self, grammar=None, tokenizer=None, *,
                 token_bytes: Optional[Sequence[bytes]] = None,
                 vocab_size: Optional[int] = None,
                 config: Any = None,
                 initial_mode: Optional[str] = None,
                 tool_args: Optional[bool] = None,
                 repeat_tool_args: Optional[bool] = None,
                 strict: Optional[bool] = None,
                 think_open_id: Optional[int] = None,
                 think_close_id: Optional[int] = None,
                 args_id: Optional[int] = None,
                 tool_calls_id: Optional[int] = None,
                 eos_token_ids: Optional[Sequence[int]] = None,
                 enabled: Optional[bool] = None,
                 log_level: int = 0):
        spec = self._coerce_config(grammar if config is None else config, strict)
        if enabled is False:
            spec.enabled = False
        elif enabled is True and grammar is None and config is None:
            spec.enabled = True
        self._enabled = bool(spec.enabled)
        if not self._enabled:
            self._init_disabled(vocab_size)
            return
        # Build llguidance tokenizer before compiling/validating grammar
        if tokenizer is None and isinstance(getattr(self, '_path', None), str):
            tokenizer = self._path
        self._lltok = get_lltokenizer(tokenizer, token_bytes=token_bytes,
                                      vocab_size=vocab_size)
        self._vocab_size = int(vocab_size or self._lltok.vocab_size)
        if self._vocab_size > int(self._lltok.vocab_size):
            # Rebuild lltok with padded vocab so LLTokenizer vocabulary matches mask width
            self._lltok = get_lltokenizer(tokenizer, token_bytes=token_bytes,
                                          vocab_size=self._vocab_size)
        self._eos_token_ids = tuple(int(x) for x in (
            eos_token_ids if eos_token_ids is not None else self._lltok.eos_tokens))
        self._think_open_id = _resolve_tag_id(tokenizer, self._lltok, 'think_open', think_open_id)
        self._think_close_id = _resolve_tag_id(tokenizer, self._lltok, 'think_close', think_close_id)
        self._args_id = _resolve_tag_id(tokenizer, self._lltok, 'args', args_id)
        self._tool_calls_id = _resolve_tag_id(tokenizer, self._lltok, 'tool_calls', tool_calls_id)
        self._tool_args = bool(spec.tool_args if tool_args is None else tool_args)
        self._repeat_tool_args = bool(spec.repeat_tool_args if repeat_tool_args is None else repeat_tool_args)
        self._initial_mode = str(initial_mode or spec.initial_mode or MODE_ACTIVE)
        if self._initial_mode not in _VALID_MODES:
            raise ValueError(f'bad initial_mode {self._initial_mode!r}')
        self._log_level = int(log_level)

        lg = _require_llguidance()
        gtext = spec.grammar
        if not gtext:
            if spec.lark is not None:
                gtext = lg.LLMatcher.grammar_from_lark(spec.lark)
            else:
                schema = spec.schema
                if schema is None:
                    schema = _JSON_OBJECT_SCHEMA if spec.kind == 'json_object' else _ANY_JSON_SCHEMA
                if spec.strict and spec.kind != 'json_object':
                    schema = _close_additional_properties(schema)
                gtext = _compile_json_grammar_text(schema)
        self._grammar_text = str(gtext)
        verr = lg.LLMatcher.validate_grammar(self._grammar_text, self._lltok)
        if verr and not str(verr).startswith('WARNING:'):
            raise ValueError(f'llguidance grammar validation failed: {verr}')
        m0 = lg.LLMatcher(self._lltok, self._grammar_text, log_level=self._log_level)
        if m0.is_error():
            raise ValueError(f'llguidance matcher init error: {m0.get_error()}')
        self._base_matcher = m0  # pristine initial matcher, only ever deep-copied
        self._n_words = (int(self._lltok.vocab_size) + 31) // 32
        self._mask_buf = np.empty(self._n_words, dtype=np.int32)
        self._version = 0
        self._reset_live_state()
        # caches
        self._cached_ver = -1
        self._cached_packed: Optional[np.ndarray] = None
        self._cached_bool_cpu = None

    def _coerce_config(self, grammar: Any, strict: Optional[bool]) -> GrammarConfig:
        if grammar is None:
            return GrammarConfig(enabled=False)
        if isinstance(grammar, GrammarConfig):
            c = GrammarConfig.from_dict(grammar.to_dict())
        elif isinstance(grammar, dict):
            t = grammar.get('type')
            if ('kind' in grammar or 'grammar' in grammar or 'lark' in grammar
                    or 'initial_mode' in grammar or 'tool_args' in grammar):
                c = GrammarConfig.from_dict(grammar)
            elif t in ('json_object', 'json_schema'):
                _rk, rschema = _extract_response_schema(grammar)
                c = GrammarConfig(kind=_rk, schema=rschema)
            elif 'schema' in grammar and 'properties' not in grammar and 'type' not in grammar:
                c = GrammarConfig.from_dict(grammar)
            else:
                c = GrammarConfig(kind='json_schema', schema=copy.deepcopy(grammar))
        elif isinstance(grammar, str):
            s = grammar.strip()
            if s.startswith('lark:'):
                c = GrammarConfig(kind='lark', lark=s[5:])
            elif s.startswith('{'):
                try:
                    obj = json.loads(s)
                except Exception:
                    obj = None
                if isinstance(obj, dict) and 'grammars' in obj:
                    c = GrammarConfig(kind='grammar', grammar=s)
                elif isinstance(obj, dict):
                    c = GrammarConfig(kind='json_schema', schema=obj)
                else:
                    raise ValueError('unrecognized grammar JSON string')
            else:
                c = GrammarConfig(kind='lark', lark=grammar)
        else:
            raise TypeError(f'unsupported grammar spec type {type(grammar)!r}')
        if strict is not None:
            c = GrammarConfig(kind=c.kind, schema=c.schema, lark=c.lark, grammar=c.grammar,
                              initial_mode=c.initial_mode, strict=bool(strict),
                              tool_args=c.tool_args, repeat_tool_args=c.repeat_tool_args,
                              enabled=c.enabled, extra=c.extra)
        return c

    def _init_disabled(self, vocab_size: Optional[int]) -> None:
        self._enabled = False
        self._lltok = None
        self._vocab_size = int(vocab_size or 0)
        self._eos_token_ids = (2,)
        self._matcher = None
        self._base_matcher = None
        self._mode = MODE_ACTIVE
        self._initial_mode = MODE_ACTIVE
        self._committed: List[int] = []
        self._eos_emitted = False
        self._matcher_fed = 0
        self._tool_args = False
        self._repeat_tool_args = False
        self._version = 0

    @classmethod
    def disabled(cls, vocab_size: Optional[int] = None) -> 'GrammarSession':
        return cls(None, vocab_size=vocab_size)

    @classmethod
    def create(cls, spec: Any, tokenizer=None, *, allow_unavailable: bool = False,
               **kwargs) -> Optional['GrammarSession']:
        """Optional factory: returns None when ``spec`` is None/disabled.

        If a grammar IS requested and llguidance is missing, raises RuntimeError
        unless ``allow_unavailable=True`` (in which case returns None).
        """
        if spec is None:
            return None
        if isinstance(spec, dict) and not spec.get('enabled', True):
            return None
        if not is_available():
            if allow_unavailable:
                return None
            _require_llguidance()
        return cls(spec, tokenizer, **kwargs)

    def _reset_live_state(self) -> None:
        self._mode = self._initial_mode
        self._matcher = self._base_matcher.deep_copy()
        self._matcher_fed = 0
        self._committed = []
        self._eos_emitted = False
        self._version += 1
        self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self._cached_ver = -1
        self._cached_packed = None
        self._cached_bool_cpu = None

    # -- basic properties -------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_ids(self) -> Tuple[int, ...]:
        return self._eos_token_ids

    @property
    def committed_tokens(self) -> List[int]:
        return list(self._committed)

    def is_accepting(self) -> bool:
        if not self._enabled:
            return True
        if self._eos_emitted or self._mode in (MODE_THINK, MODE_PRE_ARGS):
            return True
        return bool(self._matcher.is_accepting())

    def is_stopped(self) -> bool:
        if not self._enabled:
            return False
        if self._eos_emitted:
            return True
        if self._mode in (MODE_THINK, MODE_PRE_ARGS):
            return False
        return bool(self._matcher.is_stopped())

    def is_finished(self) -> bool:
        """True once EOS has been committed (or matcher stopped on completion)."""
        return bool(self._eos_emitted)

    def error(self) -> str:
        if not self._enabled or self._matcher is None:
            return ''
        return self._matcher.get_error() or ''

    # -- internal mask/state primitives -----------------------------------
    def _compute_packed_locked(self, matcher: Any, mode: str) -> np.ndarray:
        """Compute packed int32 words for active grammar state (caller manages cache)."""
        matcher.unsafe_compute_mask_ptr(self._mask_buf.ctypes.data, self._mask_buf.nbytes)
        packed = self._mask_buf.copy()
        if mode == MODE_AUTO:
            # Union with control tokens that trigger unconstrained segments.
            u32 = packed.view(np.uint32)
            for tid in (self._think_open_id, self._args_id):
                if 0 <= tid < self._vocab_size:
                    u32[tid >> 5] |= np.uint32(1 << (tid & 31))
        if self._vocab_size < int(self._lltok.vocab_size):
            bits = _packed_np_to_bool(packed, int(self._lltok.vocab_size))
            bits[self._vocab_size:] = False
            # re-pack
            packed = np.packbits(bits, bitorder='little').view(np.int32).copy()
            pad_n = self._n_words - packed.size
            if pad_n > 0:
                packed = np.concatenate([packed, np.zeros(pad_n, dtype=np.int32)])
        return packed

    def _packed_for_state(self, mode: str, matcher: Any, cache: bool = False,
                          eos_flag: Optional[bool] = None) -> Optional[np.ndarray]:
        """Return packed int32 array or None for unconstrained modes."""
        if eos_flag is None:
            eos_flag = self._eos_emitted
        if eos_flag:
            packed = np.zeros(self._n_words, dtype=np.int32)
            for e in self._eos_token_ids:
                if 0 <= e < self._vocab_size:
                    packed.view(np.uint32)[e >> 5] |= np.uint32(1 << (e & 31))
            return packed
        if mode in (MODE_THINK, MODE_PRE_ARGS):
            return None
        if cache and self._cached_ver == self._version and self._cached_packed is not None:
            return self._cached_packed
        packed = self._compute_packed_locked(matcher, mode)
        if cache:
            self._cached_packed = packed
            self._cached_ver = self._version
            self._cached_bool_cpu = None
        return packed

    @staticmethod
    def _bit_allowed(packed: Optional[np.ndarray], token_id: int) -> bool:
        if packed is None:
            return True  # unconstrained mode
        if token_id < 0:
            return False
        if token_id >= packed.size * 32:
            return False
        return bool((int(packed[token_id >> 5]) >> (token_id & 31)) & 1)

    def _step_tentative(self, mode: str, matcher: Any, fed: int, token_id: int
                       ) -> Tuple[str, Any, int, bool]:
        """Advance ``(mode, matcher, fed)`` by one already-permitted token.

        ``matcher`` must be a private/clone matcher if mode=='active' or feeding
        could occur.  Returns ``(new_mode, matcher, new_fed, ok)``.  Never enters
        error state because it only calls ``try_consume_tokens`` after mask check
        and checks return count.
        """
        if token_id in self._eos_token_ids:
            # EOS allowed only when in unconstrained mode or accepting mask
            return mode, matcher, fed, True
        if mode == MODE_THINK:
            if token_id == self._think_close_id:
                nmode = MODE_PRE_ARGS if self._tool_args else MODE_ACTIVE
                if fed:
                    matcher = self._base_matcher.deep_copy()
                    fed = 0
                return nmode, matcher, fed, True
            if token_id == self._args_id:
                if fed:
                    matcher = self._base_matcher.deep_copy()
                    fed = 0
                return MODE_ACTIVE, matcher, fed, True
            return mode, matcher, fed, True  # unconstrained body token (not fed)
        if mode == MODE_PRE_ARGS:
            if token_id == self._args_id:
                if fed:
                    matcher = self._base_matcher.deep_copy()
                return MODE_ACTIVE, matcher, 0, True
            return mode, matcher, fed, True  # unconstrained tool header/name
        if mode == MODE_AUTO:
            if token_id == self._think_open_id:
                return MODE_THINK, matcher, fed, True
            if token_id == self._args_id:
                return MODE_ACTIVE, matcher, fed, True
            ok_n = matcher.try_consume_tokens([token_id])
            if ok_n != 1:
                return mode, matcher, fed, False
            return MODE_ACTIVE, matcher, fed + 1, True
        # MODE_ACTIVE
        if self._repeat_tool_args and matcher.is_stopped():
            if token_id == self._args_id:
                return MODE_ACTIVE, self._base_matcher.deep_copy(), 0, True
            if token_id == self._tool_calls_id:
                return MODE_PRE_ARGS, self._base_matcher.deep_copy(), 0, True
            if token_id == self._think_open_id:
                return MODE_THINK, self._base_matcher.deep_copy(), 0, True
        ok_n = matcher.try_consume_tokens([token_id])
        if ok_n != 1:
            return mode, matcher, fed, False
        return MODE_ACTIVE, matcher, fed + 1, True

    def _bool_from_packed(self, packed: Optional[np.ndarray], device: Any = None):
        if packed is None:
            return None
        return _mask_to_bool_tensor(packed, self._vocab_size, device=device)

    # -- public mask API ---------------------------------------------------
    def token_mask(self, vocab_size: Optional[int] = None, device: Any = None,
                   dtype: Any = None):
        """Boolean tensor ``[vocab_size]`` (True = allowed) or ``None`` if unconstrained.

        Cached by state version; repeated calls at unchanged state are O(1) for
        CPU default and cheap device transfers when ``device`` requested.  Treat
        the returned cached tensor as read-only (``.clone()`` before mutating).
        Disabled session returns ``None`` immediately with negligible overhead.
        """
        if not self._enabled:
            return None
        packed = self._packed_for_state(self._mode, self._matcher, cache=True)
        if packed is None:
            return None
        v = int(vocab_size or self._vocab_size)
        torch = _torch()
        if device is None or torch.device(device).type == 'cpu':
            if self._cached_bool_cpu is None or self._cached_bool_cpu.numel() != v:
                self._cached_bool_cpu = torch.from_numpy(
                    _packed_np_to_bool(packed, min(v, int(self._lltok.vocab_size))).copy())
                if v > self._cached_bool_cpu.numel():
                    pad = torch.zeros(v - self._cached_bool_cpu.numel(), dtype=torch.bool)
                    self._cached_bool_cpu = torch.cat([self._cached_bool_cpu, pad], 0)
            m = self._cached_bool_cpu
            return m.to(dtype=dtype) if dtype is not None else m
        m = packed_bitmask_to_tensor(packed, vocab_size=v, device=device)
        return m.to(dtype=dtype) if dtype is not None else m

    def boolean_mask(self, vocab_size: Optional[int] = None, device: Any = None):
        """Alias of :meth:`token_mask` (boolean mask tensor or None)."""
        return self.token_mask(vocab_size=vocab_size, device=device)

    def bitmask_for_vocab(self, vocab_size: Optional[int] = None):
        """Packed 32-bit CPU ``torch.int32`` bitmask of shape ``[(V+31)//32]`` or None.

        ``None`` means unconstrained.  Bit ``(w, b)`` = token ``32*w + b`` (little
        bit order); expand with :func:`packed_bitmask_to_tensor` or
        :func:`apply_mask_to_logits`.
        """
        if not self._enabled:
            return None
        packed = self._packed_for_state(self._mode, self._matcher, cache=True)
        if packed is None:
            return None
        torch = _torch()
        t = torch.from_numpy(packed.copy())
        if vocab_size is not None:
            need = (int(vocab_size) + 31) // 32
            if t.numel() < need:
                t = torch.cat([t, torch.zeros(need - t.numel(), dtype=torch.int32)])
            else:
                t = t[:need]
        return t

    def allowed_token_ids(self) -> Optional[List[int]]:
        """List of allowed token ids at current state, or None when unconstrained."""
        if not self._enabled:
            return None
        packed = self._packed_for_state(self._mode, self._matcher, cache=True)
        if packed is None:
            return None
        return np.flatnonzero(_packed_np_to_bool(packed, self._vocab_size)).tolist()

    def apply_mask(self, logits: Any, inplace: bool = True):
        """Apply current grammar mask to 1D ``[V]`` or 2D ``[M, V]`` logits."""
        if not self._enabled:
            return logits
        return apply_mask_to_logits(logits, self.token_mask(), inplace=inplace)

    def apply_row_masks(self, row_masks: Optional[Sequence[Any]], logits: Any,
                        inplace: bool = True):
        """Apply per-row masks (each element a bool mask/tensor or None) to ``[M,V]``."""
        if not self._enabled or row_masks is None:
            return logits
        return apply_mask_to_logits(logits, list(row_masks), inplace=inplace)

    # -- commit / rollback -------------------------------------------------
    def commit_tokens(self, token_ids: Sequence[int], strict: bool = True) -> int:
        """Commit generated tokens to the live session; returns count committed.

        Handles control tokens and mode transitions; never feeds control markers
        into the JSON matcher and never poisons the matcher on invalid tokens
        (with ``strict=True`` raises ``ValueError`` at the first invalid token,
        leaving state committed exactly up to that token).
        """
        if not self._enabled:
            return 0
        if self._eos_emitted:
            return 0
        committed_n = 0
        for tid in token_ids:
            t = int(tid)
            if self._mode == MODE_ACTIVE or self._mode == MODE_AUTO:
                packed = self._packed_for_state(self._mode, self._matcher, cache=True)
                allowed = self._bit_allowed(packed, t)
            elif self._eos_emitted:
                allowed = False
            else:
                allowed = 0 <= t < self._vocab_size
            if not allowed:
                if strict:
                    raise ValueError(
                        f'token {t} is not allowed by grammar {self._grammar_text[:120]}... '
                        f'after {len(self._committed)} committed tokens in mode {self._mode}')
                break
            nmode, nmatcher, nfed, ok = self._step_tentative(
                self._mode, self._matcher, self._matcher_fed, t)
            if not ok:
                if strict:
                    raise ValueError(f'token {t} failed matcher consumption in mode {self._mode}')
                break
            self._mode, self._matcher, self._matcher_fed = nmode, nmatcher, nfed
            self._committed.append(t)
            committed_n += 1
            self._version += 1
            self._invalidate_cache()
            if t in self._eos_token_ids:
                self._eos_emitted = True
                break
        return committed_n

    def advance(self, token_ids: Sequence[int], strict: bool = True) -> int:
        """Alias for :meth:`commit_tokens`."""
        return self.commit_tokens(token_ids, strict=strict)

    def snapshot(self) -> _SessionSnapshot:
        """Lightweight immutable snapshot (deep-copies matcher; ~1 us)."""
        if not self._enabled:
            return _SessionSnapshot(self._mode, None, 0, False, 0)
        return _SessionSnapshot(self._mode, self._matcher.deep_copy(),
                                len(self._committed), self._eos_emitted,
                                self._matcher_fed)

    def restore(self, state: _SessionSnapshot) -> None:
        """Restore a prior :meth:`snapshot` state exactly."""
        if not self._enabled:
            return
        del self._committed[int(state.committed_len):]
        self._mode = state.mode
        self._matcher = state.matcher.deep_copy()
        self._matcher_fed = int(state.matcher_fed)
        self._eos_emitted = bool(state.eos_emitted)
        self._version += 1
        self._invalidate_cache()

    def rollback(self, n: int = 1) -> int:
        """Roll back last ``n`` committed tokens by exact deterministic replay."""
        if not self._enabled:
            return 0
        target = max(0, len(self._committed) - int(n))
        return self._replay_committed(self._committed[:target])

    def rollback_to(self, token_ids_or_count: Any) -> int:
        """Roll back committed history to an int remaining count or shared prefix.

        * ``int k``: roll back last ``k`` committed tokens (i.e. keep ``len - k``).
        * sequence of token ids: truncate committed history to its longest common
          prefix with the given sequence (pass a prefix to keep that prefix).
        Rebuilds matcher from pristine ``base_matcher.deep_copy()`` and replays —
        immune to any intermediate error/rollback quirks.  Returns kept length.
        """
        if not self._enabled:
            return 0
        if isinstance(token_ids_or_count, (int, np.integer)):
            target = max(0, min(len(self._committed), len(self._committed) - int(token_ids_or_count)))
        else:
            seq = [int(x) for x in token_ids_or_count]
            target = 0
            lim = min(len(seq), len(self._committed))
            while target < lim and seq[target] == self._committed[target]:
                target += 1
        return self._replay_committed(self._committed[:target])

    def _replay_committed(self, kept: Sequence[int]) -> int:
        mode = self._initial_mode
        matcher = self._base_matcher.deep_copy()
        fed = 0
        eos = False
        used = 0
        for t in kept:
            if eos:
                break
            used += 1
            if t in self._eos_token_ids:
                eos = True
                continue
            nmode, nmatcher, nfed, ok = self._step_tentative(mode, matcher, fed, int(t))
            if not ok:
                raise RuntimeError(f'history replay failed at committed token {t}')
            mode, matcher, fed = nmode, nmatcher, nfed
        self._mode, self._matcher, self._matcher_fed, self._eos_emitted = mode, matcher, fed, eos
        self._committed = list(kept[:used])
        self._version += 1
        self._invalidate_cache()
        return len(self._committed)

    def reset(self) -> None:
        """Reset to initial mode and fresh grammar matcher."""
        if not self._enabled:
            return
        self._reset_live_state()

    # -- speculative / draft helpers (non-mutating) ------------------------
    def _walk_tentative_packed(self, prefix_seq: Sequence[int], walk_seq: Sequence[int],
                               stop_on_invalid_walk: bool = True):
        """Non-mutating walk on a cloned matcher.

        Returns ``(before_packed, after_last_packed)`` where ``before_packed[i]``
        is packed mask before ``walk_seq[i]`` (after ``prefix_seq + walk_seq[:i]``),
        and ``after_last_packed`` is packed mask after all walked valid tokens.
        Stops feeding invalid walk tokens and holds state when
        ``stop_on_invalid_walk`` is True.  Never mutates ``self``.
        """
        mode, matcher, fed = self._mode, self._matcher.deep_copy(), self._matcher_fed
        eos_flag = self._eos_emitted
        for pt in prefix_seq:
            t = int(pt)
            if eos_flag:
                break
            packed = self._packed_for_state(mode, matcher, eos_flag=False)
            if t in self._eos_token_ids:
                if packed is not None and not self._bit_allowed(packed, t):
                    break
                eos_flag = True
                continue
            nmode, nmatcher, nfed, ok = self._step_tentative(mode, matcher, fed, t)
            if not ok:
                break
            mode, matcher, fed = nmode, nmatcher, nfed
        before_packed: List[Optional[np.ndarray]] = []
        for wt in walk_seq:
            t = int(wt)
            packed = self._packed_for_state(mode, matcher, eos_flag=eos_flag)
            before_packed.append(packed)
            if eos_flag:
                continue
            if t in self._eos_token_ids:
                if self._bit_allowed(packed, t):
                    eos_flag = True
                continue
            if packed is not None and not self._bit_allowed(packed, t):
                if stop_on_invalid_walk:
                    # Keep appending held-state masks for remaining positions.
                    continue
                continue
            nmode, nmatcher, nfed, ok = self._step_tentative(mode, matcher, fed, t)
            if ok:
                mode, matcher, fed = nmode, nmatcher, nfed
        last_packed = self._packed_for_state(mode, matcher, eos_flag=eos_flag)
        return before_packed, last_packed

    def allowed_draft_prefix(self, draft_token_ids: Sequence[int],
                             prefix_tokens: Optional[Sequence[int]] = None) -> int:
        """Count of leading grammar-valid draft tokens (non-mutating).

        Starts from current committed grammar state, tentatively walks optional
        ``prefix_tokens`` (e.g. ``[pending]`` in NemoChonk DFlash sessions — pass
        this when drafts follow an uncommitted pending token), and returns how
        many leading ``draft_token_ids`` satisfy the grammar mask at their
        respective positions.  Never alters ``self`` or poisons live matcher.
        """
        if not self._enabled:
            return len(draft_token_ids)
        seq = [int(x) for x in draft_token_ids]
        pre = [int(x) for x in prefix_tokens] if prefix_tokens else []
        before_packed, _ = self._walk_tentative_packed(pre, seq)
        for j, d in enumerate(seq):
            p = before_packed[j]
            if d < 0 or d >= self._vocab_size or not self._bit_allowed(p, d):
                return j
            if d in self._eos_token_ids:
                return j + 1
        return len(seq)

    def draft_token_masks(self, draft_token_ids: Sequence[int],
                          prefix_tokens: Optional[Sequence[int]] = None,
                          device: Any = None) -> List[Optional[Any]]:
        """Mask *before* each draft position: ``out[i]`` is the allowed mask that
        ``draft_token_ids[i]`` itself must satisfy.  Non-mutating.  Rows in
        unconstrained segments are ``None``.
        """
        seq = [int(x) for x in draft_token_ids]
        if not self._enabled:
            return [None] * len(seq)
        pre = [int(x) for x in prefix_tokens] if prefix_tokens else []
        before_packed, _ = self._walk_tentative_packed(pre, seq)
        return [self._bool_from_packed(p, device=device) for p in before_packed]

    def target_masks(self, inputs: Sequence[int], pos0: Optional[int] = None,
                     P: Optional[int] = None, device: Any = None) -> List[Optional[Any]]:
        """Per-row target masks aligned with ``verify_tokens(inputs)`` logits.

        ``out[r]`` is the grammar allowed mask AFTER ``inputs[:r+1]``, i.e. the
        mask for predicting the token that follows ``inputs[r]`` — apply
        ``out[r]`` directly to ``verify_logits[r]``.  Non-mutating.

        ``pos0`` is accepted for call-site symmetry (grammar state comes from
        ``self``, not from ``pos0``) and ``P`` optionally truncates the returned
        list to the first ``P`` masks.  If an ``inputs[r]`` token itself is not
        allowed by grammar, grammar state is held unchanged for subsequent
        hypothetical rows (use pre-truncated drafts via ``speculative_plan`` so
        every consumed draft prefix is grammar-valid).
        """
        seq = [int(x) for x in inputs]
        if P is not None:
            seq = seq[:max(0, int(P))]
        if not self._enabled:
            return [None] * len(seq)
        # Compute mask after each consumed prefix seq[:r+1].
        mode, matcher, fed = self._mode, self._matcher.deep_copy(), self._matcher_fed
        eos_flag = self._eos_emitted
        out_packed: List[Optional[np.ndarray]] = []
        for t in seq:
            packed_now = self._packed_for_state(mode, matcher, eos_flag=eos_flag)
            if eos_flag or (packed_now is not None and not self._bit_allowed(packed_now, t)):
                pass  # hold state on invalid token (only used beyond truncation)
            elif t in self._eos_token_ids:
                eos_flag = True
            else:
                nmode, nmatcher, nfed, ok = self._step_tentative(mode, matcher, fed, t)
                if ok:
                    mode, matcher, fed = nmode, nmatcher, nfed
            out_packed.append(self._packed_for_state(mode, matcher, eos_flag=eos_flag))
        return [self._bool_from_packed(p, device=device) for p in out_packed]

    def advance_prefix_and_masks(self, tokens: Sequence[int]) -> List[Optional[Any]]:
        """Non-mutating alias of :meth:`target_masks` (per-row post-prefix masks)."""
        return self.target_masks(tokens)

    def speculative_plan(self, draft_token_ids: Sequence[int],
                         pending: Optional[int] = None,
                         device: Any = None) -> Dict[str, Any]:
        """Prepare grammar-truncated speculative verification batch.

        Returns dict with:
          * ``drafts``: leading grammar-valid drafts ``drafts[:k]`` (length k).
          * ``verify_inputs``: tokens for ``verify_tokens`` — ``[pending] +
            drafts[:k]`` when ``pending`` is given, else ``drafts[:k]``.
          * ``row_masks``: list of length ``len(verify_inputs)`` where
            ``row_masks[r]`` masks ``verify_logits[r]`` (state after
            ``verify_inputs[:r+1]``).  ``None`` entry = unconstrained row; when
            grammar disabled ``row_masks`` itself is ``None``.
          * ``n_valid``: integer ``k`` (grammar-valid leading draft count).
          * ``pending_valid``: False iff ``pending`` is not None and itself is
            disallowed at current committed grammar state (i.e. previous round
            failed to mask the bonus logits that produced ``pending``).  In that
            case ``drafts=[]``, ``verify_inputs=[]``, ``row_masks=[]`` and
            ``n_valid=0`` are returned; caller should discard/re-sample
            ``pending`` from a target step masked by ``token_mask()`` (or resample
            from the same masked logits) instead of verifying an invalid prefix.

        After verification and target acceptance of ``P`` emitted tokens, call
        ``commit_tokens(verify_inputs[:P])`` — ``emitted`` equals
        ``inputs[:P]`` and the newly sampled bonus token stays uncommitted as next
        round's ``pending``.  If ``verify_inputs`` is empty (``pending=None`` and
        ``k=0``), fall back to a normal single-token step using
        :meth:`token_mask`.
        """
        drafts = [int(x) for x in draft_token_ids]
        if not self._enabled:
            vi = ([int(pending)] if pending is not None else []) + drafts
            return {'drafts': drafts, 'verify_inputs': vi, 'row_masks': None,
                    'n_valid': len(drafts), 'pending_valid': True}
        pre = [int(pending)] if pending is not None else []
        if pending is not None:
            p0 = self._packed_for_state(self._mode, self._matcher)
            if int(pending) < 0 or int(pending) >= self._vocab_size or not self._bit_allowed(p0, int(pending)):
                return {'drafts': [], 'verify_inputs': [], 'row_masks': [],
                        'n_valid': 0, 'pending_valid': False}
        before_packed, _ = self._walk_tentative_packed(pre, drafts)
        # before_packed[j] is mask BEFORE draft j, i.e. after full_seq[:len(pre)+j].
        # Draft j is valid iff its id is set in before_packed[j].  Note: when
        # pending is given, draft j is checked against state after pending + prior
        # drafts -> index j in before_packed (which already walked prefix pre).
        k = 0
        for j, d in enumerate(drafts):
            p = before_packed[j]
            if d < 0 or d >= self._vocab_size or not self._bit_allowed(p, d):
                break
            k += 1
            if d in self._eos_token_ids:
                break
        trunc_drafts = drafts[:k]
        verify_inputs = pre + trunc_drafts
        # verify_inputs is a prefix of full_seq = pre + drafts.  We need masks
        # AFTER verify_inputs[:r+1] for each verify row r.  Compute exact post-
        # prefix packed masks along verify_inputs directly (no wasted bool allocs).
        mode, matcher, fed = self._mode, self._matcher.deep_copy(), self._matcher_fed
        eos_flag = self._eos_emitted
        after_packed: List[Optional[np.ndarray]] = []
        for t in verify_inputs:
            packed_now = self._packed_for_state(mode, matcher, eos_flag=eos_flag)
            if eos_flag or (packed_now is not None and not self._bit_allowed(packed_now, t)):
                pass
            elif t in self._eos_token_ids:
                eos_flag = True
            else:
                nmode, nmatcher, nfed, ok = self._step_tentative(mode, matcher, fed, t)
                if ok:
                    mode, matcher, fed = nmode, nmatcher, nfed
            after_packed.append(self._packed_for_state(mode, matcher, eos_flag=eos_flag))
        row_masks = [self._bool_from_packed(p, device=device) for p in after_packed]
        return {'drafts': trunc_drafts, 'verify_inputs': verify_inputs,
                'row_masks': row_masks, 'n_valid': int(k), 'pending_valid': True}
