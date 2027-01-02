"""Production canonical NemoChonk (Mistral v15) chat formatting, parsing, and masks.

Shared by production serving (``welq.engine.nemochonk_server`` / CLI) and eval
(``welq.eval.nemochonk_chat`` delegates here so they cannot drift).

NemoChonk is an always-thinking Mistral v15 model:
  * every assistant turn is rendered ``[THINK]...[/THINK]`` (empty block when no
    reasoning trace is supplied), as in NVIDIA NeMo Automodel's
    ``empty_thinking_block`` mode;
  * tool definitions live in ``[AVAILABLE_TOOLS][{"type":"function",...}][/AVAILABLE_TOOLS]``;
  * assistant tool calls use ``[TOOL_CALLS]name[ARGS]{...}``; tool results use
    ``[TOOL_RESULTS]...[/TOOL_RESULTS]``;
  * ``[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`` is always kept.

The helpers here also normalize legacy Glaive/Mia-11 messages
(``<functioncall> {...}`` and ``FUNCTION RESPONSE: ...``) and compute the
assistant target mask: injected thinking tags and tool results are excluded;
assistant text and native tool-call tokens (``[TOOL_CALLS]``, name, ``[ARGS]``,
arguments) are included.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

FORMAT_VERSION = 'nemochonk_mistral_v15_canonical_159'
DEFAULT_REASONING_EFFORT = 'high'
VALID_REASONING_EFFORTS = ('low', 'high', 'max')


def validate_reasoning_effort(value: Any = None) -> str:
    """Validate the canonical Mistral v15 reasoning_effort setting."""
    if value is None:
        return DEFAULT_REASONING_EFFORT
    if not isinstance(value, str):
        raise ValueError(f"reasoning_effort must be one of {VALID_REASONING_EFFORTS}")
    val = value.strip().lower()
    if val not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"unsupported reasoning_effort {value!r}; expected one of "
            f"{', '.join(VALID_REASONING_EFFORTS)}")
    return val

_JSON_DECODER = json.JSONDecoder()
_FUNCTION_HEADER_RE = re.compile(
    r'(?:^|\n)\s*You are a helpful assistant with access to the following functions\.?\s*'
    r'Use them if required\s*-?\s*',
    re.IGNORECASE,
)


def _wrap_tool(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap a bare Mistral function schema in the canonical v15 tool envelope."""
    params = obj.get('parameters')
    if params is None:
        params = {}
    desc = obj.get('description')
    if desc is None:
        desc = ''
    # Key order matters for token-level parity with mistral-common: name, description, parameters.
    fn = {'name': str(obj['name']), 'description': str(desc), 'parameters': params}
    return {'type': 'function', 'function': fn}


def parse_tool_schemas(system_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract embedded JSON tool schemas from a legacy system prompt.

    Returns ``(cleaned_system_text, wrapped_tools)``.  A system prompt containing
    only the Glaive/OAI boilerplate + schemas reduces to an empty string.
    """
    text = system_text or ''
    if text.lstrip().upper().startswith('SYSTEM:'):
        text = text.lstrip()[len('SYSTEM:'):]
    tools: List[Dict[str, Any]] = []
    spans: List[Tuple[int, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        i = text.find('{', pos)
        if i < 0:
            break
        try:
            obj, end = _JSON_DECODER.raw_decode(text, i)
        except Exception:
            pos = i + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get('name'), str) and (
                'parameters' in obj or 'description' in obj):
            try:
                tools.append(_wrap_tool(obj))
            except Exception:
                pos = i + 1
                continue
            spans.append((i, end))
            pos = end
        else:
            pos = i + 1
    if not spans:
        cleaned = re.sub(_FUNCTION_HEADER_RE, '', text).strip()
        if cleaned in ('', '-'):
            cleaned = ''
        return cleaned, tools
    chunks = []
    last = 0
    for a, b in spans:
        chunks.append(text[last:a])
        last = b
    chunks.append(text[last:])
    cleaned = ''.join(chunks)
    cleaned = _FUNCTION_HEADER_RE.sub('', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()
    if cleaned in ('', '-'):
        cleaned = ''
    return cleaned, tools


def _parse_quoted_string(s: str, start: int) -> Tuple[str, int]:
    """Parse a Python/JSON single- or double-quoted string starting at ``start``."""
    q = s[start]
    i = start + 1
    escaped = False
    while i < len(s):
        ch = s[i]
        if escaped:
            escaped = False
        elif ch == '\\':
            escaped = True
        elif ch == q:
            break
        i += 1
    if i >= len(s):
        raise ValueError('unterminated quoted arguments')
    raw = s[start:i + 1]
    if q == '"':
        try:
            return json.loads(raw), i + 1
        except Exception:
            pass
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, str):
            return val, i + 1
    except Exception:
        pass
    # Best-effort fallback: strip quotes and unescape common escapes.
    inner = raw[1:-1]
    return bytes(inner, 'utf-8').decode('unicode_escape'), i + 1


def _parse_call_body(body: str) -> Tuple[str, str]:
    body = body.strip()
    body = re.sub(r'</functioncall>\s*$', '', body).strip()
    m = re.search(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"', body)
    if not m:
        m = re.search(r"'name'\s*:\s*'((?:[^'\\]|\\.)*)'", body)
    if not m:
        raise ValueError(f'functioncall missing name: {body[:120]!r}')
    try:
        name = json.loads('"' + m.group(1) + '"')
    except Exception:
        name = m.group(1)
    a = re.search(r'["\'](?:arguments|parameters)["\']\s*:\s*', body)
    if not a:
        # Some legacy Glaive rows omit the arguments field entirely.
        return str(name), '{}'
    rest = body[a.end():].lstrip()
    if not rest:
        return str(name), '{}'
    # The outer functioncall object ends at the final '}'.  Keeping the inner
    # argument literal intact avoids mis-terminating single-quoted payloads that
    # contain apostrophes (e.g. "[User's Name]" in Glaive send_email examples).
    inner = rest.rstrip()
    if inner.endswith('}'):
        inner = inner[:-1].rstrip()
    if not inner:
        return str(name), '{}'
    if inner[0] in ('"', "'"):
        q = inner[0]
        if inner[-1] == q:
            if q == '"':
                try:
                    val = json.loads(inner)
                    if isinstance(val, str):
                        return str(name), val
                except Exception:
                    pass
            try:
                val = ast.literal_eval(inner)
                if isinstance(val, str):
                    return str(name), val
            except Exception:
                pass
            # Best-effort unescape of the explicitly quoted payload.
            payload = inner[1:-1]
            out = []
            i = 0
            while i < len(payload):
                ch = payload[i]
                if ch == '\\' and i + 1 < len(payload):
                    nxt = payload[i + 1]
                    mp = {'n': '\n', 't': '\t', 'r': '\r', '\\': '\\',
                          "'": "'", '"': '"'}
                    out.append(mp.get(nxt, '\\' + nxt))
                    i += 2
                else:
                    out.append(ch)
                    i += 1
            return str(name), ''.join(out)
        return str(name), inner
    if inner[0] in ('{', '['):
        try:
            obj, _end = _JSON_DECODER.raw_decode(inner)
            return str(name), json.dumps(obj, ensure_ascii=False)
        except Exception:
            return str(name), inner
    # Bare scalar/boolean/null arguments.
    try:
        val = ast.literal_eval(inner)
    except Exception:
        val = inner
    return str(name), val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)


def parse_legacy_function_calls(content: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Split a legacy assistant message into leftover text + canonical tool_calls."""
    content = content or ''
    if '<functioncall>' not in content:
        return content, []
    positions = [m.start() for m in re.finditer(r'<functioncall>', content)]
    before = content[:positions[0]]
    calls: List[Dict[str, Any]] = []
    for idx, pos in enumerate(positions):
        end = positions[idx + 1] if idx + 1 < len(positions) else len(content)
        body = content[pos + len('<functioncall>'):end]
        # A closing tag may appear before the next call/end.
        close = body.find('</functioncall>')
        if close >= 0:
            body = body[:close]
        name, args = _parse_call_body(body)
        calls.append({'type': 'function',
                      'function': {'name': name, 'arguments': args}})
    # If calls were interleaved, keep non-call text before the first call only.
    return before.rstrip(), calls


def parse_function_responses(content: str) -> Optional[List[str]]:
    """Return tool-result payloads if a user message is legacy FUNCTION RESPONSE text."""
    if not isinstance(content, str):
        return None
    pat = re.compile(r'(?m)(?:^|\n)\s*FUNCTION RESPONSE:\s*')
    matches = list(pat.finditer(content))
    if not matches:
        return None
    pre = content[:matches[0].start()].strip()
    if pre:
        return None
    out = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        seg = content[start:end].strip()
        out.append(seg)
    return out


def _content_text(content: Any) -> str:
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        vals = []
        for p in content:
            if isinstance(p, dict):
                if 'text' in p:
                    vals.append(str(p.get('text') or ''))
                elif 'thinking' in p:
                    vals.append('[THINK]' + str(p.get('thinking') or '') + '[/THINK]')
            else:
                vals.append(str(p))
        return '\n'.join(vals)
    return str(content)


def _normalize_tool_calls(raw_tcs: List[Any]) -> List[Dict[str, Any]]:
    out = []
    for tc in raw_tcs or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get('function') if isinstance(tc.get('function'), dict) else tc
        name = fn.get('name')
        if not name:
            continue
        args = fn.get('arguments', '{}')
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        out.append({'type': 'function', 'function': {'name': str(name), 'arguments': str(args)}})
    return out


def _tool_call_text(tc: Dict[str, Any]) -> str:
    fn = tc.get('function') if isinstance(tc.get('function'), dict) else tc
    return '[TOOL_CALLS]' + str(fn.get('name', '')) + '[ARGS]' + str(fn.get('arguments', ''))


def normalize_conversation(messages: List[Dict[str, Any]],
                            extra_tools: Optional[List[Dict[str, Any]]] = None
                            ) -> Dict[str, Any]:
    """Convert raw/legacy conversations to template-ready Mistral v15 messages.

    Returns dict with:
      * ``messages``: messages for the shipped ``chat_template.jinja``;
      * ``tools``: wrapped tools list for the template ``tools=`` kwarg;
      * ``assistant_segments``: expected emitted text/target metadata per assistant turn.
    """
    raw_system_parts: List[str] = []
    tools: List[Dict[str, Any]] = []
    if extra_tools:
        for t in extra_tools:
            if isinstance(t, dict) and 'type' in t and 'function' in t:
                tools.append(t)
            elif isinstance(t, dict) and isinstance(t.get('name'), str):
                tools.append(_wrap_tool(t))

    norm: List[Dict[str, Any]] = []
    assistant_meta: List[Dict[str, Any]] = []

    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get('role', 'user'))
        if role == 'system':
            sys_text = _content_text(m.get('content'))
            cleaned, found = parse_tool_schemas(sys_text)
            tools.extend(found)
            if cleaned:
                raw_system_parts.append(cleaned)
            continue
        if role in ('developer',):
            role = 'system'
        if role == 'system':
            raw_system_parts.append(_content_text(m.get('content')))
            continue
        if role == 'assistant':
            content = _content_text(m.get('content'))
            # Already-requested thinking content is preserved verbatim; otherwise the
            # always-thinking model gets an explicit empty [THINK][/THINK] block.
            think_field = None
            if isinstance(m.get('reasoning_content'), str) and m.get('reasoning_content'):
                think_field = ('reasoning_content', m['reasoning_content'])
            elif isinstance(m.get('thinking'), str) and m.get('thinking'):
                think_field = ('thinking', m['thinking'])
            if think_field is not None:
                think_tags = '[THINK]' + think_field[1] + '[/THINK]'
            else:
                think_tags = '[THINK][/THINK]'
            text_part, legacy_calls = parse_legacy_function_calls(content)
            existing_calls = _normalize_tool_calls(m.get('tool_calls') or [])
            calls = existing_calls if existing_calls else legacy_calls
            target_text = text_part
            seg_text = think_tags + target_text + ''.join(_tool_call_text(tc) for tc in calls)
            nm: Dict[str, Any] = {'role': 'assistant',
                                  'content': (target_text if think_field is not None
                                              else think_tags + target_text)}
            if think_field is not None:
                nm[think_field[0]] = think_field[1]
            if calls:
                nm['tool_calls'] = calls
            norm.append(nm)
            assistant_meta.append({'think_len': len(think_tags),
                                   'target_len': len(seg_text),
                                   'seg_text': seg_text,
                                   'n_tool_calls': len(calls)})
            continue
        if role == 'tool':
            content = _content_text(m.get('content'))
            norm.append({'role': 'tool', 'content': content})
            continue
        # user or other role
        content = _content_text(m.get('content'))
        if role == 'user':
            responses = parse_function_responses(content)
            if responses is not None:
                for resp in responses:
                    norm.append({'role': 'tool', 'content': resp})
                continue
        norm.append({'role': role, 'content': content})

    if raw_system_parts:
        sys_text = '\n\n'.join(p for p in raw_system_parts if p)
        if sys_text:
            norm.insert(0, {'role': 'system', 'content': sys_text})
    return {'messages': norm, 'tools': tools, 'assistant_segments': assistant_meta}


def render_nemochonk_text(tok, messages: List[Dict[str, Any]],
                          add_generation_prompt: bool = False,
                          reasoning_effort: str = DEFAULT_REASONING_EFFORT,
                          extra_tools: Optional[List[Dict[str, Any]]] = None
                          ) -> Tuple[str, Dict[str, Any]]:
    reasoning_effort = validate_reasoning_effort(reasoning_effort)
    norm = normalize_conversation(messages, extra_tools=extra_tools)
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt,
                  reasoning_effort=reasoning_effort)
    if norm['tools']:
        kwargs['tools'] = norm['tools']
    text = tok.apply_chat_template(norm['messages'], **kwargs)
    return text, norm


def _header_end(text: str) -> int:
    end = 0
    for tag in ('[SYSTEM_PROMPT]', '[AVAILABLE_TOOLS]', '[MODEL_SETTINGS]'):
        close = '[/SYSTEM_PROMPT]' if tag == '[SYSTEM_PROMPT]' else (
            '[/AVAILABLE_TOOLS]' if tag == '[AVAILABLE_TOOLS]' else '[/MODEL_SETTINGS]')
        i = text.find(tag, end)
        if i == -1:
            continue
        j = text.find(close, i + len(tag))
        if j != -1:
            j += len(close)
            if j > end:
                end = j
    return end


def encode_nemochonk_conversation(tok, messages: List[Dict[str, Any]],
                                  add_generation_prompt: bool = False,
                                  reasoning_effort: str = DEFAULT_REASONING_EFFORT,
                                  extra_tools: Optional[List[Dict[str, Any]]] = None
                                  ) -> Dict[str, Any]:
    """Render canonical Mistral v15 text and compute assistant target token mask.

    The returned dict is compatible with the old ``encode_conversation`` fields
    plus audit and tool fields.  Target tokens include assistant text and native
    tool-call tokens but exclude injected thinking tags and tool-result spans.
    """
    text, norm = render_nemochonk_text(tok, messages,
                                       add_generation_prompt=add_generation_prompt,
                                       reasoning_effort=reasoning_effort,
                                       extra_tools=extra_tools)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc['input_ids']]
    offs = enc['offset_mapping']

    # Locate every emitted non-system message sequentially after the header.
    spans: List[Tuple[int, int]] = []
    cursor = _header_end(text)
    segs = list(norm['assistant_segments'])
    ai = 0
    for nm in norm['messages']:
        role = nm['role']
        if role == 'system':
            continue
        if role == 'assistant':
            info = segs[ai]; ai += 1
            piece = info['seg_text']
        else:
            piece = nm.get('content', '')
        if not piece:
            continue
        idx = text.find(piece, cursor)
        if idx < 0:
            raise ValueError(f'rendered segment not found in template output: role={role} '
                             f'piece={piece[:80]!r}')
        if role == 'assistant':
            info = segs[ai - 1]
            a = idx + info['think_len']
            b = idx + info['target_len']
            if b > a:
                spans.append((a, b))
        cursor = idx + len(piece)
    mask = [0] * len(ids)
    for i, (s, e) in enumerate(offs):
        if e <= s:
            continue
        for a, b in spans:
            if s < b and e > a:
                mask[i] = 1
                break
    if mask:
        mask[0] = 0
    tpos = [i for i, x in enumerate(mask) if x]

    def _cnt(tokid: int) -> int:
        return sum(1 for x in ids if x == tokid)

    tid = lambda s: int(tok.convert_tokens_to_ids(s))
    audit = dict(
        format_version=FORMAT_VERSION,
        reasoning_effort=reasoning_effort,
        n_tools=len(norm['tools']),
        n_assistant_turns=sum(1 for m in messages if m.get('role') == 'assistant'),
        n_tool_calls=sum(1 for m in messages if m.get('role') == 'assistant'
                         for _ in (parse_legacy_function_calls(_content_text(m.get('content')))[1]
                                   if '<functioncall>' in _content_text(m.get('content')) else
                                   _normalize_tool_calls(m.get('tool_calls') or []))),
        n_tool_results=sum(len(parse_function_responses(_content_text(m.get('content'))) or [])
                           for m in messages if m.get('role') == 'user') +
                        sum(1 for m in messages if m.get('role') == 'tool'),
        token_counts={
            '[THINK]': _cnt(tid('[THINK]')),
            '[/THINK]': _cnt(tid('[/THINK]')),
            '[AVAILABLE_TOOLS]': _cnt(tid('[AVAILABLE_TOOLS]')),
            '[/AVAILABLE_TOOLS]': _cnt(tid('[/AVAILABLE_TOOLS]')),
            '[TOOL_CALLS]': _cnt(tid('[TOOL_CALLS]')),
            '[ARGS]': _cnt(tid('[ARGS]')),
            '[TOOL_RESULTS]': _cnt(tid('[TOOL_RESULTS]')),
            '[/TOOL_RESULTS]': _cnt(tid('[/TOOL_RESULTS]')),
            '[MODEL_SETTINGS]': _cnt(tid('[MODEL_SETTINGS]')),
            '[/MODEL_SETTINGS]': _cnt(tid('[/MODEL_SETTINGS]')),
        },
        legacy_functioncall_in_text=bool(re.search(r'<functioncall>|FUNCTION RESPONSE:', text)),
        has_model_settings='[MODEL_SETTINGS]' in text,
        has_available_tools='[AVAILABLE_TOOLS]' in text,
    )
    prompt_payload = json.dumps({'messages': norm['messages'], 'tools': norm['tools'],
                                 'reasoning_effort': reasoning_effort,
                                 'format_version': FORMAT_VERSION},
                                sort_keys=True, ensure_ascii=False)
    ph = hashlib.sha256(prompt_payload.encode('utf-8')).hexdigest()
    return dict(ids=ids, mask=mask, tpos=tpos, prompt_sha256=ph,
                assistant_tokens=len(tpos), n_tokens=len(ids), text=text,
                text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
                ids_sha256=hashlib.sha256(json.dumps(ids).encode('utf-8')).hexdigest(),
                tools=norm['tools'], format_audit=audit)



# ---------------------------------------------------------------------------
# Production request encoding (server / CLI share this with eval formatting)
# ---------------------------------------------------------------------------
def encode_chat(tok, messages: List[Dict[str, Any]],
                add_generation_prompt: bool = True,
                reasoning_effort: Any = DEFAULT_REASONING_EFFORT,
                tools: Optional[List[Dict[str, Any]]] = None,
                extra_tools: Optional[List[Dict[str, Any]]] = None) -> List[int]:
    """Encode an OpenAI-style conversation into canonical Mistral v15 token ids.

    ``reasoning_effort`` accepts ``low``/``high``/``max`` (default ``high``);
    invalid values raise ``ValueError``.  ``tools`` is the OpenAI tool array
    (``[{"type":"function","function":{...}}]``); legacy bare schemas are also
    accepted by :func:`normalize_conversation`.
    """
    if not isinstance(messages, list):
        raise ValueError('messages must be a list')
    effort = validate_reasoning_effort(reasoning_effort)
    merged = list(tools or [])
    if extra_tools:
        merged.extend(extra_tools or [])
    text, _norm = render_nemochonk_text(
        tok, messages, add_generation_prompt=add_generation_prompt,
        reasoning_effort=effort, extra_tools=merged or None)
    return [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]


def messages_have_images(messages: Any) -> bool:
    """True if any message content list carries an OpenAI image/image_url part."""
    if not isinstance(messages, list):
        return False
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get('content')
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get('type') in ('image', 'image_url'):
                    return True
    return False


def image_sources_from_messages(messages: List[Dict[str, Any]]) -> List[Any]:
    """Extract image URLs (data URI / path / http) or inline image objects in order."""
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        c = m.get('content')
        if not isinstance(c, list):
            continue
        for part in c:
            if not isinstance(part, dict):
                continue
            t = part.get('type')
            if t == 'image_url':
                u = part.get('image_url')
                out.append(u.get('url') if isinstance(u, dict) else u)
            elif t == 'image':
                out.append(part.get('image', part.get('image_url')))
    return out


def render_multimodal_text(tok, messages: List[Dict[str, Any]],
                           reasoning_effort: Any = DEFAULT_REASONING_EFFORT,
                           tools: Optional[List[Dict[str, Any]]] = None,
                           add_generation_prompt: bool = True) -> str:
    """Render Mistral-v15 template text preserving [IMG] placeholders for images."""
    if not isinstance(messages, list):
        raise ValueError('messages must be a list')
    effort = validate_reasoning_effort(reasoning_effort)
    clean = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get('role')
        c = m.get('content')
        if isinstance(c, list):
            parts = []
            for part in c:
                if not isinstance(part, dict):
                    continue
                pt = part.get('type')
                if pt == 'text':
                    parts.append({'type': 'text', 'text': str(part.get('text') or '')})
                elif pt in ('image', 'image_url'):
                    parts.append({'type': 'image'})
            c_new = parts
        else:
            c_new = c if c is not None else ''
        clean.append({'role': role, 'content': c_new})
    return tok.apply_chat_template(
        clean, tokenize=False, add_generation_prompt=add_generation_prompt,
        reasoning_effort=effort, tools=tools if tools else None)


# ---------------------------------------------------------------------------
# Output parser: [THINK]...[/THINK], post-think content, [TOOL_CALLS]...
# ---------------------------------------------------------------------------
_THINK_OPEN = '[THINK]'
_THINK_CLOSE = '[/THINK]'
_TOOL_OPEN = '[TOOL_CALLS]'
_ARGS_OPEN = '[ARGS]'
_ALL_MARKERS = (_THINK_OPEN, _THINK_CLOSE, _TOOL_OPEN, _ARGS_OPEN)


def _partial_marker_len(buf: str, markers) -> int:
    """Longest suffix of ``buf`` that is a proper prefix of any marker."""
    best = 0
    for m in markers:
        lim = min(len(buf), len(m) - 1)
        for n in range(lim, 0, -1):
            if buf.endswith(m[:n]):
                if n > best:
                    best = n
                break
    return best


def _scan_json_value(buf: str):
    """Return (raw_args, rest, complete) for a leading JSON value/string in buf."""
    if not buf:
        return '', '', False
    s = buf.lstrip()
    lead_ws = len(buf) - len(s)
    if not s:
        return '', '', False
    ch = s[0]
    if ch in '{[':
        depth = 0; in_str = False; esc = False
        for i, c in enumerate(s):
            if in_str:
                if esc:
                    esc = False
                elif c == '\\':
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c in '{[':
                depth += 1
            elif c in '}]':
                depth -= 1
                if depth == 0:
                    return buf[lead_ws:lead_ws + i + 1], buf[lead_ws + i + 1:], True
        return '', '', False
    if ch == '"':
        esc = False
        for i in range(1, len(s)):
            c = s[i]
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                return buf[lead_ws:lead_ws + i + 1], buf[lead_ws + i + 1:], True
        return '', '', False
    # Bare scalar: complete only at next tool marker or whitespace boundary.
    m = s.find(_TOOL_OPEN)
    if m >= 0:
        return buf[lead_ws:lead_ws + m].strip(), buf[lead_ws + m:], True
    # whitespace after a scalar can delimit it
    import re as _re
    mm = _re.match(r'[^\s]+(?:\s|$)', s)
    if mm and mm.group(0) and (mm.group(0)[-1:].isspace() or len(s) > len(mm.group(0))):
        tok = mm.group(0).strip()
        return tok, buf[lead_ws + len(mm.group(0)):], True
    return '', '', False


class NemoChonkOutputParser:
    """Incremental parser for NemoChonk output (reasoning/content/tool calls).

    ``feed(chunk)`` accepts arbitrary text chunks (including single-token chunks
    and tags split across chunk boundaries) and returns a list of OpenAI-style
    streaming deltas.  ``finish()`` flushes any buffered text and returns
    ``(deltas, finish_reason)``.  ``result`` always holds the accumulated
    ``content``, ``reasoning_content``, ``tool_calls`` and ``finish_reason``.
    """

    def __init__(self):
        self._state = 'start'   # start|think|content|after_tool|tool_name|tool_args
        self._buf = ''
        self._name = ''
        self._tool_index = 0
        self._finished = False
        self.reasoning_content = ''
        self.content = ''
        self.tool_calls: List[Dict[str, Any]] = []
        self.finish_reason = 'stop'
        self._seen_tool = False

    @property
    def result(self) -> Dict[str, Any]:
        return {
            'content': self.content,
            'reasoning_content': self.reasoning_content,
            'tool_calls': list(self.tool_calls),
            'finish_reason': self.finish_reason,
        }

    @staticmethod
    def _tool_call_id(idx: int, name: str, args: str) -> str:
        h = hashlib.sha1((str(name) + '\x00' + str(args)).encode('utf-8')).hexdigest()[:12]
        return f'call_{idx}_{h}'

    def _emit_reasoning(self, piece: str, out: List[Dict[str, Any]]):
        if piece:
            self.reasoning_content += piece
            out.append({'reasoning_content': piece})

    def _emit_content(self, piece: str, out: List[Dict[str, Any]]):
        if piece and not piece.isspace():
            # Preserve whitespace in content; only avoid emitting empty pieces.
            pass
        if piece:
            self.content += piece
            out.append({'content': piece})

    def _complete_tool(self, name: str, args: str, out: List[Dict[str, Any]]):
        name = (name or '').strip()
        args = (args or '').strip()
        if not args:
            args = '{}'
        idx = self._tool_index
        self._tool_index += 1
        call = {
            'id': self._tool_call_id(idx, name, args),
            'type': 'function',
            'function': {'name': name, 'arguments': args},
        }
        self.tool_calls.append(call)
        self._seen_tool = True
        out.append({'tool_calls': [{
            'index': idx, 'id': call['id'], 'type': 'function',
            'function': {'name': name, 'arguments': args},
        }]})

    def feed(self, chunk: str) -> List[Dict[str, Any]]:
        if self._finished:
            raise RuntimeError('parser already finished')
        if chunk:
            self._buf += str(chunk)
        out: List[Dict[str, Any]] = []
        while True:
            buf = self._buf
            if self._state == 'start':
                # Hold prefixes of leading [THINK] / [TOOL_CALLS].
                stripped = buf
                if not stripped:
                    break
                if stripped.startswith(_THINK_OPEN):
                    self._buf = stripped[len(_THINK_OPEN):]
                    self._state = 'think'
                    continue
                if stripped.startswith(_TOOL_OPEN):
                    self._state = 'content'
                    continue
                # Could the buffer still become THINK / TOOL_OPEN?
                if any(m.startswith(stripped) for m in (_THINK_OPEN, _TOOL_OPEN)):
                    break
                # No think block: content begins immediately.
                self._state = 'content'
                continue
            if self._state == 'think':
                idx = buf.find(_THINK_CLOSE)
                if idx >= 0:
                    self._emit_reasoning(buf[:idx], out)
                    self._buf = buf[idx + len(_THINK_CLOSE):]
                    self._state = 'content'
                    continue
                hold = _partial_marker_len(buf, (_THINK_CLOSE,))
                emit = buf[:len(buf) - hold] if hold else buf
                if emit:
                    self._emit_reasoning(emit, out)
                    self._buf = buf[len(emit):]
                break
            if self._state == 'content':
                idx = buf.find(_TOOL_OPEN)
                if idx >= 0:
                    self._emit_content(buf[:idx], out)
                    self._buf = buf[idx + len(_TOOL_OPEN):]
                    self._state = 'tool_name'
                    continue
                hold = _partial_marker_len(buf, (_TOOL_OPEN,))
                emit = buf[:len(buf) - hold] if hold else buf
                if emit:
                    self._emit_content(emit, out)
                    self._buf = buf[len(emit):]
                break
            if self._state == 'after_tool':
                # Skip whitespace between parallel tool calls, but preserve it
                # if ordinary post-tool content follows.
                s = buf.lstrip()
                if not s:
                    # Hold whitespace until the next chunk disambiguates it.
                    break
                if s.startswith(_TOOL_OPEN):
                    self._buf = s[len(_TOOL_OPEN):]
                    self._state = 'tool_name'
                    continue
                self._state = 'content'
                continue
            if self._state == 'tool_name':
                idx = buf.find(_ARGS_OPEN)
                if idx >= 0:
                    self._name = buf[:idx].strip()
                    self._buf = buf[idx + len(_ARGS_OPEN):]
                    self._state = 'tool_args'
                    continue
                # wait for [ARGS] (partial marker may be at end)
                if len(buf) > 256:
                    # malformed tool header; treat as content fallback
                    self._emit_content(_TOOL_OPEN + buf, out)
                    self._buf = ''
                    self._state = 'content'
                    break
                break
            if self._state == 'tool_args':
                # Wait for a complete JSON value; otherwise check for next call.
                raw, rest, complete = _scan_json_value(buf)
                if complete:
                    self._complete_tool(self._name, raw, out)
                    self._buf = rest
                    self._state = 'after_tool'
                    continue
                nxt = buf.find(_TOOL_OPEN)
                if nxt > 0:
                    # Non-JSON/bare args terminated by the next tool marker.
                    self._complete_tool(self._name, buf[:nxt], out)
                    self._buf = buf[nxt + len(_TOOL_OPEN):]
                    self._state = 'tool_name'
                    continue
                # Keep buffering until more text arrives.
                break
            break
        self._update_finish_reason()
        return out

    def finish(self) -> Tuple[List[Dict[str, Any]], str]:
        out: List[Dict[str, Any]] = []
        if not self._finished:
            self._finished = True
            buf = self._buf
            self._buf = ''
            if self._state == 'think':
                if buf:
                    self._emit_reasoning(buf, out)
            elif self._state in ('content', 'start', 'after_tool'):
                if buf:
                    self._emit_content(buf, out)
            elif self._state == 'tool_name':
                # Incomplete tool header; ignore marker, keep any name as content?
                pass
            elif self._state == 'tool_args':
                raw = buf.strip()
                if raw:
                    self._complete_tool(self._name, raw, out)
                elif self._name:
                    self._complete_tool(self._name, '{}', out)
            self._update_finish_reason()
        return out, self.finish_reason

    def _update_finish_reason(self):
        self.finish_reason = 'tool_calls' if self._seen_tool else 'stop'


def parse_nemochonk_output(text: str) -> Dict[str, Any]:
    """Parse a complete NemoChonk output string into content/reasoning/tool_calls."""
    parser = NemoChonkOutputParser()
    parser.feed(text or '')
    parser.finish()
    return parser.result


__all__ = [
    'FORMAT_VERSION', 'DEFAULT_REASONING_EFFORT', 'VALID_REASONING_EFFORTS',
    'validate_reasoning_effort', 'parse_tool_schemas', 'parse_legacy_function_calls',
    'parse_function_responses', 'normalize_conversation', 'render_nemochonk_text',
    'encode_nemochonk_conversation', 'encode_chat', 'NemoChonkOutputParser',
    'parse_nemochonk_output',
]
