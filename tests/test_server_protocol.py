import json
import re
import numpy as np
import pytest
import torch

from welq.server import (JSONModeConstraint, _ensure_json_vocab, _json_gpu_ids,
                         _scan_output, validate_json_response)


class _FakeTokModel:
    def __init__(self):
        chars = [chr(i) for i in range(32, 127)] + list('\n\t')
        # keep unique printable ASCII chars (including space, quote, backslash)
        self.bytes_list = [c.encode('utf-8') for c in chars]
        self.vocab = 256
        self.byte_to_id = {}
        for i, b in enumerate(self.bytes_list):
            if len(b) == 1 and b[0] not in self.byte_to_id:
                self.byte_to_id[b[0]] = i

    def decode_single_token_bytes(self, i):
        if i < len(self.bytes_list):
            return self.bytes_list[i]
        return f'<|reserved_{i}|>'.encode()

    def encode(self, text, disallowed_special=()):
        out = []
        for b in text.encode('utf-8'):
            if b not in self.byte_to_id:
                raise ValueError(f'cannot encode byte {b}')
            out.append(self.byte_to_id[b])
        return out

    def decode(self, ids):
        return b''.join(self.decode_single_token_bytes(int(i)) for i in ids).decode('utf-8', errors='ignore')


class _FakeTok:
    def __init__(self):
        self.model = _FakeTokModel()
        self.vocab_size = 256


class _FakeServer:
    def __init__(self):
        self.tok = _FakeTok()
        self._json_token_bytes = None
    _ensure_json_vocab = _ensure_json_vocab
    _json_gpu_ids = _json_gpu_ids


def _run_constraint(rf, device='cpu'):
    s = _FakeServer()
    c = JSONModeConstraint(s, rf)
    g = torch.Generator().manual_seed(0)
    for _ in range(400):
        if c.done():
            break
        logits = torch.randn(256, generator=g).to(device)
        tok = c.sample_token(logits, temperature=0.0, top_p=1.0, top_k=0)
        c.accept(tok)
    assert c.done(), 'constraint did not finish'
    return c.text()


def test_json_object_constraint_valid():
    s = _FakeServer()
    c = JSONModeConstraint(s, {'type': 'json_object'})
    logits = torch.zeros(256)
    for _ in range(100):
        if c.done():
            break
        tok = c.sample_token(logits, 0.0, 1.0, 0)
        c.accept(tok)
    obj = json.loads(c.text())
    ok, _o, _e = validate_json_response(c.text(), {'type': 'json_object'})
    assert ok and isinstance(obj, dict)


def test_json_schema_nested_required_types():
    schema = {'type': 'object', 'additionalProperties': False,
              'properties': {'user': {'type': 'object', 'properties': {
                  'name': {'type': 'string'}, 'age': {'type': 'integer'}},
                  'required': ['name', 'age']},
                  'tags': {'type': 'array', 'items': {'type': 'string'}},
                  'score': {'type': 'number'}, 'ok': {'type': 'boolean'}},
              'required': ['user', 'tags', 'score', 'ok']}
    rf = {'type': 'json_schema', 'json_schema': {'schema': schema}}
    text = _run_constraint(rf)
    obj = json.loads(text)
    ok, _o, _e = validate_json_response(text, rf)
    assert ok
    assert isinstance(obj['user'], dict)
    assert isinstance(obj['user']['name'], str) and isinstance(obj['user']['age'], int)
    assert isinstance(obj['tags'], list) and isinstance(obj['score'], (int, float))
    assert isinstance(obj['ok'], bool)


def test_json_schema_enum_and_constraint_rejects_bad_output():
    rf = {'type': 'json_schema', 'json_schema': {'schema': {
        'type': 'object', 'required': ['status'],
        'properties': {'status': {'type': 'string', 'enum': ['ok', 'fail']}}}}}
    text = _run_constraint(rf)
    obj = json.loads(text)
    assert obj['status'] == 'ok'
    ok, _o, _e = validate_json_response('{"status": "bogus"}', rf)
    assert not ok


def test_scan_output_thinking_and_tools():
    r, c, calls = _scan_output('<think>plan</think>Hello <tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>', True, True, [], True)
    assert r == 'plan' and c.strip() == 'Hello'
    assert len(calls) == 1 and calls[0]['function']['name'] == 'f'


def test_prefix_cache_longest_valid_slot_selection():
    from welq.engine.qwen4_engine import PrefixStateCache, EOS
    cache = PrefixStateCache.__new__(PrefixStateCache)
    cache._slots = []
    cache.last_hit_kind = None; cache.last_hit_tokens = 0
    cache.anchor_hits = 0; cache.latest_hits = 0
    class FakeEng:
        pass
    eng = FakeEng(); cache.eng = eng
    toks = list(range(1100))
    eng.hist = [EOS, EOS] + toks
    def mk(kind, n):
        return dict(kind=kind, tokens=np.asarray(list(range(n)), dtype=np.int64))
    cache._slots = [mk('anchor', 1000), mk('latest', 200)]
    s = cache.find(toks)
    assert s['kind'] == 'anchor' and cache.last_hit_tokens == 1000
    assert cache.anchor_hits == 1
    cache._slots.append(dict(kind='latest', tokens=np.asarray(list(range(800)), dtype=np.int64)))
    s2 = cache.find(toks)
    assert s2['kind'] == 'anchor' and cache.last_hit_tokens == 1000


@pytest.mark.gpu
def test_json_gpu_constraint_smoke():
    import torch
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('cuda unavailable')
    rf = {'type': 'json_schema', 'json_schema': {'schema': {
        'type': 'object', 'required': ['x'],
        'properties': {'x': {'type': 'string'}}}}}
    text = _run_constraint(rf, device='cuda')
    ok, _o, _e = validate_json_response(text, rf)
    assert ok
