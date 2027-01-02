"""Canonical Sage-A1.5 (`qwen3_5_moe`) chat/tool/reasoning/Verification formatter.

Shared by calibration, evaluation, CLI and OpenAI-compatible serving so they can
never drift.  The exact checkpoint ``chat_template.jinja`` is authoritative; this
module pins it, exposes Verification Mode and ``spawn_subagent`` tools, computes
assistant target masks, and provides an incremental output parser.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

FORMAT_VERSION = 'sage_a15_qwen3_5_canonical_168'
IM_START = '<|im_start|>'
IM_END = '<|im_end|>'
TOOL_CALL_OPEN = '<tool_call>'
TOOL_CALL_CLOSE = '</tool_call>'
TOOL_RESP_OPEN = '<tool_response>'
TOOL_RESP_CLOSE = '</tool_response>'
THINK_OPEN = ' thinking'
THINK_CLOSE = '</think>'
VERIFY_TAIL = 'Verification protocol: enabled'
VERIFY_TRIGGER = '\n\n' + VERIFY_TAIL


def load_sage_tokenizer(model_dir, **kwargs):
    from transformers import AutoTokenizer
    model_dir = Path(model_dir)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True,
                                        local_files_only=True, **kwargs)
    tpl = model_dir / 'chat_template.jinja'
    if tpl.exists():
        tok.chat_template = tpl.read_text()
    return tok


def render_sage_text(tok, messages: Sequence[Dict[str, Any]], *,
                     add_generation_prompt: bool = False,
                     tools: Optional[Sequence[Dict[str, Any]]] = None,
                     enable_thinking: bool = True,
                     preserve_thinking: bool = False,
                     verification: bool = False) -> str:
    msgs = normalize_sage_messages(messages)
    if verification:
        if not msgs or msgs[0].get('role') != 'system' or not str(msgs[0].get('content') or '').strip():
            raise ValueError('verification=true requires a non-empty system message')
    kwargs: Dict[str, Any] = dict(tokenize=False, add_generation_prompt=bool(add_generation_prompt),
                                  enable_thinking=bool(enable_thinking),
                                  preserve_thinking=bool(preserve_thinking))
    if tools:
        kwargs['tools'] = list(tools)
    if verification:
        kwargs['verification'] = True
    return tok.apply_chat_template(msgs, **kwargs)


def encode_sage_text(tok, text: str) -> List[int]:
    return [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ''
    if isinstance(content, list):
        parts = []
        for x in content:
            if isinstance(x, dict):
                if 'text' in x:
                    parts.append(str(x['text']))
                elif 'image' in x or x.get('type') == 'image_url':
                    parts.append('<|vision_start|><|image_pad|><|vision_end|>')
            else:
                parts.append(str(x))
        return ''.join(parts)
    return str(content)


def normalize_sage_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get('role', 'user')
        if role not in ('system', 'user', 'assistant', 'tool'):
            role = 'user'
        d: Dict[str, Any] = {'role': role, 'content': _content_text(m.get('content'))}
        if role == 'assistant':
            if m.get('reasoning_content') is not None:
                d['reasoning_content'] = str(m.get('reasoning_content') or '')
            if m.get('tool_calls'):
                tcs = []
                for tc in m['tool_calls']:
                    fn = tc.get('function') if isinstance(tc, dict) else None
                    if not isinstance(fn, dict):
                        continue
                    args = fn.get('arguments', {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {'input': args}
                    tcs.append({'type': 'function',
                                'function': {'name': str(fn.get('name', '')),
                                             'arguments': args if isinstance(args, dict) else {'input': args}}})
                if tcs:
                    d['tool_calls'] = tcs
        out.append(d)
    return out


def encode_sage_conversation(tok, messages: Sequence[Dict[str, Any]], *,
                             tools: Optional[Sequence[Dict[str, Any]]] = None,
                             enable_thinking: bool = True,
                             preserve_thinking: bool = False,
                             verification: bool = False,
                             add_generation_prompt: bool = False) -> Dict[str, Any]:
    """Render canonical text and compute assistant target mask.

    Label convention: assistant body tokens (including closing `<|im_end|>`),
    excluding the `<|im_start|>assistant\n` header; context/tool/user tokens masked.
    """
    norm = normalize_sage_messages(messages)
    text = render_sage_text(tok, norm, add_generation_prompt=add_generation_prompt,
                            tools=tools, enable_thinking=enable_thinking,
                            preserve_thinking=preserve_thinking, verification=verification)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc['input_ids']]
    offs = enc['offset_mapping']
    spans: List[Tuple[int, int]] = []
    header = IM_START + 'assistant\n'
    pos = 0
    while True:
        i = text.find(header, pos)
        if i < 0:
            break
        a = i + len(header)
        j = text.find(IM_END, a)
        if j < 0:
            b = len(text)
        else:
            b = j + len(IM_END)
        spans.append((a, b))
        pos = b
    mask = [0] * len(ids)
    for k, (s, e) in enumerate(offs):
        if e <= s:
            continue
        if any(s < b and e > a for a, b in spans):
            mask[k] = 1
    if mask:
        mask[0] = 0
    ph = hashlib.sha256(json.dumps({'messages': norm, 'tools': list(tools or []),
                                    'verification': bool(verification)},
                                   sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    return dict(input_ids=ids, assistant_mask=mask, tpos=[i for i, x in enumerate(mask) if x],
                text=text, prompt_sha256=ph, n_assistant_turns=sum(1 for m in norm if m['role'] == 'assistant'),
                n_tools=len(tools or []), verification=bool(verification))


def render_sage_tool_call(tool_call: Dict[str, Any]) -> str:
    fn = tool_call.get('function', tool_call) if isinstance(tool_call, dict) else {}
    name = str(fn.get('name', ''))
    args = fn.get('arguments', {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {'input': args}
    lines = [TOOL_CALL_OPEN, f'<function={name}>']
    for k, v in (args or {}).items():
        lines.append(f'<parameter={k}>')
        if isinstance(v, str):
            lines.append(v)
        else:
            lines.append(json.dumps(v, ensure_ascii=False))
        lines.append('</parameter>')
    lines.extend(['</function>', TOOL_CALL_CLOSE])
    return '\n'.join(lines)


def parse_sage_tool_calls(text: str) -> List[Dict[str, Any]]:
    calls = []
    for m in re.finditer(r'<tool_call>(.*?)</tool_call>', text or '', flags=re.S):
        body = m.group(1).strip()
        fm = re.search(r'<function=(.*?)>(.*?)</function>', body, flags=re.S)
        if not fm:
            continue
        name = fm.group(1).strip()
        params: Dict[str, Any] = {}
        for pm in re.finditer(r'<parameter=(.*?)>(.*?)</parameter>', fm.group(2), flags=re.S):
            key = pm.group(1).strip()
            val = pm.group(2)
            if val.startswith('\n'):
                val = val[1:]
            if val.endswith('\n'):
                val = val[:-1]
            dec = val
            try:
                dec = json.loads(val)
            except Exception:
                pass
            params[key] = dec
        calls.append({'name': name, 'arguments': params})
    return calls


class SageA15OutputParser:
    """Incremental parser for Sage assistant text -> reasoning/content/tool_calls."""

    def __init__(self, start_in_think: bool = True):
        self._state = 'think' if start_in_think else 'content'
        self._buf = ''
        self._tool_index = 0
        self.reasoning_content = ''
        self.content = ''
        self.tool_calls: List[Dict[str, Any]] = []
        self.finish_reason = 'stop'
        self._finished = False
        self._pending_text = ''

    @property
    def result(self) -> Dict[str, Any]:
        return {'content': self.content, 'reasoning_content': self.reasoning_content,
                'tool_calls': list(self.tool_calls), 'finish_reason': self.finish_reason}

    @staticmethod
    def _tool_call_id(idx: int, name: str, args: str) -> str:
        h = hashlib.sha1((str(name) + '\x00' + str(args)).encode()).hexdigest()[:12]
        return f'call_{idx}_{h}'

    def _emit_reasoning(self, piece: str, out: List[Dict[str, Any]]):
        if piece:
            self.reasoning_content += piece
            out.append({'reasoning_content': piece})

    def _emit_content(self, piece: str, out: List[Dict[str, Any]]):
        if piece:
            self.content += piece
            out.append({'content': piece})

    def _parse_tool_block(self, body: str, out: List[Dict[str, Any]]):
        calls = parse_sage_tool_calls(TOOL_CALL_OPEN + body + TOOL_CALL_CLOSE)
        if not calls:
            return
        for src in calls:
            name = src['name']
            args_obj = src['arguments']
            args = json.dumps(args_obj, ensure_ascii=False, sort_keys=True)
            idx = self._tool_index; self._tool_index += 1
            call = {'id': self._tool_call_id(idx, name, args), 'type': 'function',
                    'function': {'name': name, 'arguments': args}}
            self.tool_calls.append(call)
            out.append({'tool_calls': [{'index': idx, 'id': call['id'], 'type': 'function',
                                        'function': {'name': name, 'arguments': args}}]})

    def feed(self, chunk: str) -> List[Dict[str, Any]]:
        if not chunk or self._finished:
            return []
        self._buf += chunk
        out: List[Dict[str, Any]] = []
        while self._buf:
            if self._state == 'think':
                i = self._buf.find(THINK_CLOSE)
                if i < 0:
                    # keep a tail that could be a partial close tag
                    keep = len(THINK_CLOSE) - 1
                    if len(self._buf) > keep:
                        emit = self._buf[:-keep]
                        self._buf = self._buf[-keep:]
                        self._emit_reasoning(emit, out)
                    break
                piece = self._buf[:i]
                self._emit_reasoning(piece, out)
                self._buf = self._buf[i + len(THINK_CLOSE):]
                self._state = 'content'
                continue
            if self._state == 'content':
                i = self._buf.find(TOOL_CALL_OPEN)
                if i < 0:
                    keep = max(0, len(TOOL_CALL_OPEN) - 1)
                    if len(self._buf) > keep:
                        emit = self._buf[:-keep] if keep else self._buf
                        self._buf = self._buf[-keep:] if keep else ''
                        self._emit_content(emit, out)
                    break
                if i > 0:
                    self._emit_content(self._buf[:i], out)
                    self._buf = self._buf[i:]
                j = self._buf.find(TOOL_CALL_CLOSE)
                if j < 0:
                    break
                end = j + len(TOOL_CALL_CLOSE)
                body = self._buf[len(TOOL_CALL_OPEN):j]
                self._buf = self._buf[end:]
                self._parse_tool_block(body, out)
                continue
            break
        return out

    def finish(self) -> Tuple[List[Dict[str, Any]], str]:
        out: List[Dict[str, Any]] = []
        if self._buf:
            if self._state == 'think':
                self._emit_reasoning(self._buf, out)
                if THINK_CLOSE not in self._buf:
                    self._state = 'content'
            else:
                self._emit_content(self._buf, out)
            self._buf = ''
        self._finished = True
        if self.tool_calls:
            self.finish_reason = 'tool_calls'
        else:
            self.finish_reason = 'stop'
        return out, self.finish_reason


def spawn_subagent_tool_schema() -> Dict[str, Any]:
    return {
        'type': 'function',
        'function': {
            'name': 'spawn_subagent',
            'description': (
                'Dispatch one or more sub-agents IN PARALLEL to investigate independent '
                'sub-questions. Each sub-agent has access to google_search and read_page '
                'but CANNOT see your conversation. You MUST give each sub-agent everything '
                'it needs via the `task`, `context`, and `expected_output` fields. Sub-agents '
                'return structured JSON: {answer, status, evidence, unresolved_issues}.'
            ),
            'parameters': {
                'type': 'object',
                'properties': {
                    'tasks': {
                        'type': 'array',
                        'minItems': 1,
                        'description': 'List of independent sub-tasks to dispatch in parallel.',
                        'items': {
                            'type': 'object',
                            'properties': {
                                'task': {'type': 'string', 'description': 'Self-contained sub-question. The sub-agent has no other context.'},
                                'context': {'type': 'string', 'description': 'Background facts and constraints the sub-agent needs.'},
                                'expected_output': {'type': 'string', 'description': "Form of the desired answer (e.g. 'a year YYYY', 'a person name')."},
                            },
                            'required': ['task', 'context', 'expected_output'],
                        },
                    },
                },
                'required': ['tasks'],
            },
        },
    }
