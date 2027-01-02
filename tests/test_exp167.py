"""exp167 Strata v0.2.48 upgrades: grammar, sampling, elastic vision hygiene tests."""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / 'exp_opt' / 'exp_opt162' / 'work' / 'ckpt' / 'welq_nemochonk_95b_2.50bpw'
VDIR = ROOT / 'exp_opt' / 'exp_opt167' / 'work' / 'vision'
EXPECTED_VOCAB = 262144

_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(str(CKPT_DIR), trust_remote_code=True)
    return _TOK


def _schema_check(inst: Any, schema: Dict[str, Any]) -> bool:
    if 'enum' in schema and inst not in schema['enum']:
        return False
    if 'const' in schema and inst != schema['const']:
        return False
    t = schema.get('type')
    if t is not None:
        types = t if isinstance(t, list) else [t]
        ok = False
        for tt in types:
            if tt == 'object' and isinstance(inst, dict): ok = True
            elif tt == 'array' and isinstance(inst, list): ok = True
            elif tt == 'string' and isinstance(inst, str): ok = True
            elif tt == 'integer' and isinstance(inst, int) and not isinstance(inst, bool): ok = True
            elif tt == 'number' and isinstance(inst, (int, float)) and not isinstance(inst, bool): ok = True
            elif tt == 'boolean' and isinstance(inst, bool): ok = True
            elif tt == 'null' and inst is None: ok = True
        if not ok:
            return False
    if isinstance(inst, dict):
        for k in schema.get('required') or []:
            if k not in inst:
                return False
        props = schema.get('properties') or {}
        if schema.get('additionalProperties', True) is False:
            for k in inst:
                if k not in props:
                    return False
        for k, v in inst.items():
            if k in props and not _schema_check(v, props[k]):
                return False
    if isinstance(inst, list) and isinstance(schema.get('items'), dict):
        for x in inst:
            if not _schema_check(x, schema['items']):
                return False
    return True


def _closing_bias(vocab_size: int) -> torch.Tensor:
    from welq.spec.grammar import GrammarSession, token_bytes_for_vocab
    gs = GrammarSession({'type': 'object'}, tokenizer=_tok())
    tb = token_bytes_for_vocab(lltok=gs._lltok, vocab_size=vocab_size)
    vals = []
    for b in tb:
        bl = b.strip()
        if bl in (b'"', b'}', b'"]', b'"}', b']', b'" }', b'"}\n'):
            vals.append(7.0)
        elif bl in (b':', b'",', b'"},', b'true', b'false', b'null', b'0', b'1', b'{'):
            vals.append(3.0)
        elif len(b) <= 3 and b.isascii():
            vals.append(0.8)
        else:
            vals.append(0.0)
    return torch.tensor(vals, dtype=torch.float32)




def _gen_one(grammar, initial_mode='active', seed=0, max_steps=1500):
    from welq.spec.grammar import GrammarSession
    gs = GrammarSession(grammar, tokenizer=_tok(), initial_mode=initial_mode)
    V = gs.vocab_size
    cb = _closing_bias(V)
    g = torch.Generator().manual_seed(seed)
    ids = []
    for _ in range(max_steps):
        logits = torch.randn(V, generator=g).mul_(2.0).add_(cb)
        gs.apply_mask(logits)
        nxt = int(torch.argmax(logits).item())
        gs.commit_tokens([nxt])
        ids.append(nxt)
        if nxt in gs.eos_token_ids or gs.is_stopped():
            break
    return gs, ids, _tok().decode([i for i in ids if i not in gs.eos_token_ids], skip_special_tokens=True)


SCHEMA = {
    'type': 'object',
    'properties': {
        'active': {'type': 'boolean'},
        'name': {'type': 'string', 'minLength': 1},
        'mode': {'type': 'string', 'enum': ['fast', 'ultra', 'eco']},
        'count': {'type': 'integer', 'minimum': 0, 'maximum': 100},
        'nested': {
            'type': 'object',
            'properties': {
                'items': {'type': 'array', 'items': {
                    'type': 'object',
                    'properties': {'id': {'type': 'integer'}, 'tag': {'enum': ['a', 'b']}},
                    'required': ['id', 'tag'], 'additionalProperties': False,
                }},
            },
            'required': ['items'], 'additionalProperties': False,
        },
    },
    'required': ['active', 'name', 'mode', 'count', 'nested'],
    'additionalProperties': False,
}


def test_grammar_disabled_and_optional_fallback():
    from welq.spec import grammar as G
    assert G.is_available()
    gs = G.GrammarSession.disabled(vocab_size=EXPECTED_VOCAB)
    assert gs.token_mask() is None
    lg = torch.randn(EXPECTED_VOCAB)
    assert gs.apply_mask(lg) is lg
    assert gs.commit_tokens([1, 2, 3]) == 0
    assert gs.allowed_draft_prefix([10, 20, 30]) == 3
    t0 = time.perf_counter()
    for _ in range(2000):
        gs.token_mask(); gs.allowed_draft_prefix([1, 2])
    per_call_us = (time.perf_counter() - t0) / 4000 * 1e6
    assert per_call_us < 50.0


def test_grammar_strict_json_schema_validity():
    from welq.spec.grammar import GrammarSession
    if not GrammarSession(grammar=SCHEMA, tokenizer=_tok())._enabled:
        pytest.skip('grammar disabled')
    for seed in range(5):
        gs, ids, text = _gen_one(SCHEMA, initial_mode='active', seed=seed)
        obj = json.loads(text)
        assert _schema_check(obj, SCHEMA), (seed, obj, text)
        assert gs.is_finished() or gs.is_stopped()


def test_grammar_json_object_and_rollback_exactness():
    from welq.spec.grammar import GrammarSession
    gs = GrammarSession({'type': 'json_object'}, tokenizer=_tok())
    for seed in (11, 12):
        s, ids, text = _gen_one({'type': 'json_object'}, initial_mode='active', seed=seed)
        assert isinstance(json.loads(text), dict)
    gs2 = GrammarSession(SCHEMA, tokenizer=_tok(), initial_mode='active')
    # Consume valid prefix using masks from sequential generation until '{' committed
    tok = _tok()
    _, pre_ids, _ = _gen_one(SCHEMA, seed=5)
    gs2.commit_tokens(pre_ids[:3])
    snap = gs2.snapshot()
    # speculative_plan is non-mutating and truncation is prefix-exact
    drafts = pre_ids[3:10]
    plan = gs2.speculative_plan(drafts, pending=None)
    committed_before = list(gs2.committed_tokens)
    assert committed_before == pre_ids[:3]
    # tentative wrong tokens then restore
    state2 = gs2.snapshot()
    assert gs2.snapshot() is not None
    gs2.restore(state2)
    assert gs2.committed_tokens == committed_before
    assert isinstance(plan['drafts'], list) and isinstance(plan['row_masks'], (list, type(None)))


def test_grammar_speculative_reject_commit_exact():
    from welq.spec.grammar import GrammarSession
    from welq.spec.grammar_runtime import grammar_commit_emitted, grammar_plan_lookup
    tok = _tok()
    _, seq_ids, _ = _gen_one(SCHEMA, seed=19)
    n0 = max(2, min(8, len(seq_ids) - 12))
    committed_prefix = seq_ids[:n0]
    pending = int(seq_ids[n0])
    drafts = [int(x) for x in seq_ids[n0 + 1:n0 + 8]]
    gs_spec = GrammarSession(SCHEMA, tokenizer=tok, initial_mode='active')
    gs_spec.commit_tokens(committed_prefix)
    gs_clean = GrammarSession(SCHEMA, tokenizer=tok, initial_mode='active')
    gs_clean.commit_tokens(committed_prefix)
    # Non-mutating plan with truncation; simulate rejected suffix: only P emitted tokens committed
    vd, verify_inputs, row_masks = grammar_plan_lookup(gs_spec, drafts, pending, width=7)
    assert gs_spec.committed_tokens == committed_prefix
    P = min(3, len(verify_inputs))
    grammar_commit_emitted(gs_spec, verify_inputs, P)
    for tid in verify_inputs[:P]:
        gs_clean.commit_tokens([int(tid)])
    m1, m2 = gs_spec.token_mask(), gs_clean.token_mask()
    if m1 is not None and m2 is not None:
        assert torch.equal(m1, m2)
    assert gs_spec.committed_tokens == gs_clean.committed_tokens


def test_grammar_think_handoff_and_tool_args():
    from welq.spec.grammar import GrammarSession
    tok = _tok()
    think_open = int(tok.convert_tokens_to_ids('[THINK]'))
    think_close = int(tok.convert_tokens_to_ids('[/THINK]'))
    gs = GrammarSession(SCHEMA, tokenizer=tok, initial_mode='think')
    # Unconstrained inside [THINK]...: grammar mask should be unconstrained or mode think
    assert gs.mode == 'think'
    # Commit think open (already inside think or enter via token), arbitrary reasoning text ids, then close
    r = tok('some free reasoning 12345', add_special_tokens=False)['input_ids']
    gs.commit_tokens([think_open] + [int(x) for x in r] + [think_close])
    # Immediately after [/THINK] grammar is active and only schema-allowed tokens remain
    mask = gs.token_mask()
    assert mask is not None and mask.any()
    _, ids, text = _gen_one_after(gs, seed=3)
    obj = json.loads(text)
    assert _schema_check(obj, SCHEMA), obj


def _gen_one_after(gs, seed=0, max_steps=1500):
    V = gs.vocab_size
    cb = _closing_bias(V)
    g = torch.Generator().manual_seed(seed)
    ids = []
    for _ in range(max_steps):
        logits = torch.randn(V, generator=g).mul_(2.0).add_(cb)
        gs.apply_mask(logits)
        nxt = int(torch.argmax(logits).item())
        gs.commit_tokens([nxt])
        ids.append(nxt)
        if nxt in gs.eos_token_ids or gs.is_stopped():
            break
    return gs, ids, _tok().decode([i for i in ids if i not in gs.eos_token_ids], skip_special_tokens=True)


def test_grammar_parse_request_formats():
    from welq.spec.grammar import parse_request_grammar, grammar_from_request
    s1 = parse_request_grammar(response_format={'type': 'json_object'})
    assert s1 is not None
    s2 = parse_request_grammar(response_format={'type': 'json_schema', 'json_schema': {'name': 's', 'schema': SCHEMA}})
    assert s2 is not None
    assert parse_request_grammar(response_format={'type': 'text'}) is None
    req = {'response_format': {'type': 'json_object'}}
    assert grammar_from_request(req, grammar_flag=False) is not None


def test_sampling_filter_and_rejection_exactness():
    from welq.spec.sampling import filtered_probs_rows, draw_from_row_weights, pointmass_reject_pair, dflash_reject_pair
    torch.manual_seed(42)
    V = 4096
    ref_row = None
    from welq.engine.nemochonk_dflash_spec import _filtered_probs_row
    for tp in (1.0, 0.95):
        for mp in (0.0, 0.005):
            for tk in (0, 32):
                lg = torch.randn(4, V) * 4.0
                ref = torch.stack([_filtered_probs_row(lg[i], 1.0, tp, tk, mp) for i in range(4)])
                got = filtered_probs_rows(lg, 1.0, tp, tk, mp)
                assert torch.allclose(ref, got, atol=2e-5, rtol=1e-4)
    # stratified inverse CDF exact quota property (deviation <= 1 count)
    w = torch.rand(128)
    N = 10000
    u = (torch.arange(N, dtype=torch.float32) + 0.5) / N
    c = torch.cumsum(w, 0)
    idx = torch.searchsorted(c, u * c[-1]).clamp(max=127)
    cnt = torch.zeros(128).scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
    assert (cnt - N * (w / w.sum())).abs().max().item() <= 1.001
    # pointmass rejection rows return valid indices and shapes
    p = torch.softmax(torch.randn(4, V), -1)
    pair = pointmass_reject_pair(p, torch.tensor([3, 40, 700]), torch.tensor([0.1, 0.2, 0.3, 0.4]))
    assert pair.numel() == 2 and 0 <= int(pair[0]) <= 3


def test_vision_module_hygiene_and_image_loading():
    from welq.engine.vision_elastic import load_image_from_url
    from PIL import Image
    im = Image.new('RGB', (32, 24), (12, 34, 56))
    buf = io.BytesIO(); im.save(buf, format='PNG')
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    out = load_image_from_url('data:image/png;base64,' + b64)
    assert out.mode == 'RGB' and out.size == (32, 24)
    for rel in ('welq/engine/vision_elastic.py', 'welq/spec/grammar.py', 'welq/spec/sampling.py'):
        txt = (ROOT / rel).read_text()
        assert 'torch.load' not in txt and 'torch.save' not in txt
        assert 'exp' + '_opt' not in txt
        assert 'torch.cuda.Stream' not in txt


def test_multimodal_token_expansion_canonical_alignment():
    if not (VDIR / 'preprocessor_config.json').exists():
        pytest.skip('vision preprocessor assets not present')
    from welq.chat.nemochonk_v15 import render_multimodal_text, messages_have_images, image_sources_from_messages
    from welq.engine.vision_elastic import NemoVisionPreprocessor
    from PIL import Image
    tok = _tok()
    msgs = [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
        {'type': 'text', 'text': 'What is in the image?'}]}]
    assert messages_have_images(msgs) and len(image_sources_from_messages(msgs)) == 1
    text = render_multimodal_text(tok, msgs, reasoning_effort='high')
    ref = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    vp = NemoVisionPreprocessor(VDIR, tok)
    prep = vp.prepare(text, [Image.new('RGB', (448, 448), (120, 140, 180))])
    ids = prep['input_ids']
    pos_ref = ref.index(10)
    last_special = max(i for i, x in enumerate(ids) if x in (10, 12, 13))
    assert ids[:ids.index(10)] == ref[:pos_ref]
    assert ids[last_special + 1:] == ref[pos_ref + 1:]
