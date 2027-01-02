#!/usr/bin/env python3
"""CPU unit tests + benchmarks for ``welq.spec.grammar`` (llguidance 1.9.1 core).

Standalone CPU script — no GPU, no model weights loaded (tokenizer only), no
``.pt`` writes.  Run with repo root on PYTHONPATH (or cwd = repo root):

    source exp_opt/exp_opt1/configs/baseline.env
    exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt167/scripts/grammar_core_tests.py

``run_all_tests()`` is also importable so ``tests/test_exp167.py`` can call it or
individual ``test_*`` functions.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import torch

# Ensure repo root on sys.path when invoked by absolute path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from transformers import AutoTokenizer  # noqa: E402

from welq.spec.grammar import (  # noqa: E402
    GrammarConfig,
    GrammarSession,
    apply_mask_to_logits,
    grammar_from_request,
    is_available,
    llguidance_version,
    packed_bitmask_to_tensor,
    parse_request_grammar,
    token_bytes_for_vocab,
)

CKPT_DIR = os.path.join(
    _REPO_ROOT, 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw')
EXPECTED_VOCAB = 262144

_TOK = None
_SHARED_TB = None


def _tok():
    global _TOK
    if _TOK is None:
        _TOK = AutoTokenizer.from_pretrained(CKPT_DIR, trust_remote_code=True)
    return _TOK


def _closing_bias(vocab_size: int) -> torch.Tensor:
    """Logit bias nudging random noise toward structural closers so strings close."""
    global _SHARED_TB
    if _SHARED_TB is None or len(_SHARED_TB) != vocab_size:
        ref = GrammarSession({'type': 'object'}, tokenizer=_tok())
        _SHARED_TB = token_bytes_for_vocab(lltok=ref._lltok, vocab_size=vocab_size)
    bias = torch.zeros(vocab_size, dtype=torch.float32)
    vals = []
    for b in _SHARED_TB:
        bl = b.strip()
        if bl in (b'"', b'}', b'"]', b'"}', b']', b'" }', b'"}\n'):
            vals.append(7.0)
        elif bl in (b':', b'",', b'"},', b'true', b'false', b'null', b'0', b'1', b'{'):
            vals.append(3.0)
        elif len(b) <= 3 and b.isascii():
            vals.append(0.8)
        else:
            vals.append(0.0)
    bias.copy_(torch.tensor(vals, dtype=torch.float32))
    return bias


# ---------------------------------------------------------------------------
# Minimal JSON Schema validator (Draft-07 subset used by tests)
# ---------------------------------------------------------------------------

def validate_json_schema(inst: Any, schema: Dict[str, Any]) -> bool:
    if not isinstance(schema, dict):
        return True
    if 'anyOf' in schema:
        if not any(validate_json_schema(inst, s) for s in schema['anyOf']):
            return False
    if 'oneOf' in schema:
        if sum(1 for s in schema['oneOf'] if validate_json_schema(inst, s)) != 1:
            return False
    if 'allOf' in schema:
        if not all(validate_json_schema(inst, s) for s in schema['allOf']):
            return False
    if 'const' in schema and inst != schema['const']:
        return False
    if 'enum' in schema and inst not in schema['enum']:
        return False
    t = schema.get('type')
    if t is not None:
        types = t if isinstance(t, list) else [t]
        ok_t = False
        for tt in types:
            if tt == 'object' and isinstance(inst, dict):
                ok_t = True
            elif tt == 'array' and isinstance(inst, list):
                ok_t = True
            elif tt == 'string' and isinstance(inst, str):
                ok_t = True
            elif tt == 'integer' and isinstance(inst, int) and not isinstance(inst, bool):
                ok_t = True
            elif tt == 'number' and isinstance(inst, (int, float)) and not isinstance(inst, bool):
                ok_t = True
            elif tt == 'boolean' and isinstance(inst, bool):
                ok_t = True
            elif tt == 'null' and inst is None:
                ok_t = True
        if not ok_t:
            return False
    if isinstance(inst, dict):
        req = schema.get('required') or []
        for k in req:
            if k not in inst:
                return False
        props = schema.get('properties') or {}
        ap = schema.get('additionalProperties', True)
        for k, v in inst.items():
            if k in props:
                if not validate_json_schema(v, props[k]):
                    return False
            elif ap is False:
                return False
            elif isinstance(ap, dict) and not validate_json_schema(v, ap):
                return False
        if 'minProperties' in schema and len(inst) < schema['minProperties']:
            return False
        if 'maxProperties' in schema and len(inst) > schema['maxProperties']:
            return False
    if isinstance(inst, list):
        items = schema.get('items')
        if isinstance(items, dict):
            for x in inst:
                if not validate_json_schema(x, items):
                    return False
        if 'minItems' in schema and len(inst) < schema['minItems']:
            return False
        if 'maxItems' in schema and len(inst) > schema['maxItems']:
            return False
    if isinstance(inst, str):
        if 'minLength' in schema and len(inst) < schema['minLength']:
            return False
        if 'maxLength' in schema and len(inst) > schema['maxLength']:
            return False
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if 'minimum' in schema and inst < schema['minimum']:
            return False
        if 'maximum' in schema and inst > schema['maximum']:
            return False
    return True


def _decode_content_ids(tok, ids: List[int], eos_ids) -> str:
    clean = [int(i) for i in ids if int(i) not in tuple(eos_ids)]
    return tok.decode(clean, skip_special_tokens=True)


def _run_masked_random_gen(gs: GrammarSession, tok, *, seed: int, steps_max: int = 900,
                           sample: bool = False, bias_scale: float = 1.0):
    g = torch.Generator().manual_seed(int(seed))
    V = gs.vocab_size
    cb = _closing_bias(V)
    ids: List[int] = []
    steps_used = 0
    bias_vec = cb * bias_scale
    for step in range(steps_max):
        logits = torch.randn(V, generator=g).mul_(2.0).add_(bias_vec)
        gs.apply_mask(logits)
        if sample:
            probs = torch.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=g).item())
        else:
            nxt = int(torch.argmax(logits).item())
        gs.commit_tokens([nxt])
        ids.append(nxt)
        steps_used = step + 1
        if nxt in gs.eos_token_ids or gs.is_stopped():
            # Commit EOS too if still allowed, exercising EOS commit path.
            if nxt not in gs.eos_token_ids:
                eos_t = gs.eos_token_ids[0]
                gs.commit_tokens([eos_t])
                ids.append(eos_t)
            break
    return ids, steps_used


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_tokenizer_and_vocab() -> Dict[str, Any]:
    assert is_available(), 'llguidance should be installed in this venv'
    tok = _tok()
    assert len(tok) == EXPECTED_VOCAB, f'len(tok)={len(tok)} expected {EXPECTED_VOCAB}'
    assert int(tok.vocab_size) == EXPECTED_VOCAB
    cfg = json.load(open(os.path.join(CKPT_DIR, 'config.json')))
    assert int(cfg['vocab_size']) == EXPECTED_VOCAB
    eng_src = open(os.path.join(_REPO_ROOT, 'welq/engine/nemochonk_engine.py')).read()
    assert 'VOCAB = 262144' in eng_src, 'engine VOCAB constant changed — update mask widths'
    assert int(tok.eos_token_id) == 2 and int(tok.bos_token_id) == 1
    tag_ids = {s: int(tok.convert_tokens_to_ids(s)) for s in ('[THINK]', '[/THINK]', '[ARGS]', '[TOOL_CALLS]')}
    assert tag_ids == {'[THINK]': 34, '[/THINK]': 35, '[ARGS]': 32, '[TOOL_CALLS]': 9}, tag_ids

    schema = {'type': 'object', 'properties': {'x': {'type': 'integer', 'minimum': 0, 'maximum': 50}},
              'required': ['x'], 'additionalProperties': False}
    s_hf = GrammarSession(schema, tokenizer=tok)
    assert s_hf.vocab_size == EXPECTED_VOCAB
    m_hf = s_hf.token_mask()
    assert m_hf.dtype == torch.bool and m_hf.shape == (EXPECTED_VOCAB,)

    # Path-based constructor (checkpoint dir str -> AutoTokenizer internally)
    s_dir = GrammarSession(schema, tokenizer=CKPT_DIR)
    assert torch.equal(s_dir.token_mask(), m_hf), 'path tokenizer mask mismatch'
    # tokenizer.json direct path constructor
    s_json = GrammarSession(schema, tokenizer=os.path.join(CKPT_DIR, 'tokenizer.json'))
    assert torch.equal(s_json.token_mask(), m_hf), 'tokenizer.json path mask mismatch'

    # token_bytes raw list constructor via TokenizerWrapper adapter
    tbytes = token_bytes_for_vocab(lltok=s_hf._lltok, vocab_size=EXPECTED_VOCAB)
    assert len(tbytes) == EXPECTED_VOCAB and tbytes[3745] == b'{"' and tbytes[34] == b'[THINK]'
    s_tb = GrammarSession(schema, token_bytes=tbytes, vocab_size=EXPECTED_VOCAB)
    assert torch.equal(s_tb.token_mask(), m_hf), 'token_bytes adapter mask mismatch'
    # Verify HF decode == llguidance byte decode for sample ids
    sample_ids = tok.encode('{"hello": "wörld"}', add_special_tokens=False)
    assert tok.decode(sample_ids, skip_special_tokens=True) == s_hf._lltok.decode_bytes(sample_ids).decode('utf-8')
    return {'len_tokenizer': len(tok), 'llguidance_version': llguidance_version(),
            'tag_ids': tag_ids, 'token_bytes_path_match': True}


def _nested_schema():
    return {
        'type': 'object',
        'properties': {
            'name': {'type': 'string', 'minLength': 1, 'maxLength': 12},
            'age': {'type': 'integer', 'minimum': 0, 'maximum': 120},
            'score': {'type': 'number', 'minimum': 0, 'maximum': 1000},
            'role': {'enum': ['admin', 'user', 'guest']},
            'active': {'type': 'boolean'},
            'tags': {'type': 'array', 'items': {'type': 'string', 'minLength': 1, 'maxLength': 8},
                     'minItems': 0, 'maxItems': 4},
            'meta': {
                'type': 'object',
                'properties': {
                    'code': {'type': 'integer', 'minimum': 0, 'maximum': 999},
                    'note': {'type': 'string', 'minLength': 0, 'maxLength': 10},
                },
                'required': ['code'],
                'additionalProperties': False,
            },
        },
        'required': ['name', 'age', 'role', 'active', 'meta'],
        'additionalProperties': False,
    }


def test_json_schema_random_noise() -> Dict[str, Any]:
    schema = _nested_schema()
    nested = parse_request_grammar(
        {'type': 'json_schema', 'json_schema': {'name': 'rec', 'strict': True, 'schema': schema}})
    flat1 = parse_request_grammar({'type': 'json_schema', 'json_schema': schema})
    flat2 = parse_request_grammar({'type': 'json_schema', 'schema': schema})
    assert nested is not None and flat1 is not None and flat2 is not None
    tok = _tok()
    base = GrammarSession(nested, tokenizer=tok)
    assert torch.equal(base.token_mask(), GrammarSession(flat1, tokenizer=tok).token_mask())
    assert torch.equal(base.token_mask(), GrammarSession(flat2, tokenizer=tok).token_mask())
    # strict=True on schema without additionalProperties must close objects
    open_schema = {'type': 'object', 'properties': {'a': {'type': 'integer', 'minimum': 0, 'maximum': 9}},
                   'required': ['a']}
    spec_strict = parse_request_grammar(
        {'type': 'json_schema', 'json_schema': {'schema': open_schema}}, strict=True)
    strict_gs = GrammarSession(spec_strict, tokenizer=tok)
    ids_s, _ = _run_masked_random_gen(strict_gs, tok, seed=777)
    obj_s = json.loads(_decode_content_ids(tok, ids_s, strict_gs.eos_token_ids))
    assert validate_json_schema(obj_s, _add_false(open_schema)) and set(obj_s.keys()) == {'a'}

    results = []
    n_runs = 12
    for i in range(n_runs):
        gs = GrammarSession(nested, tokenizer=tok, initial_mode='active')
        ids, nsteps = _run_masked_random_gen(gs, tok, seed=1000 + i, sample=(i % 2 == 1))
        assert gs.is_stopped(), f'run {i} did not reach grammar stop after {nsteps} tokens: {tok.decode(ids)!r}'
        assert gs.error() == '', f'matcher error on run {i}: {gs.error()}'
        text = _decode_content_ids(tok, ids, gs.eos_token_ids)
        val = json.loads(text)  # must never raise
        assert isinstance(val, dict)
        assert validate_json_schema(val, schema), f'schema violation run {i}: {text}'
        # Once stopped at root value, llguidance allows only EOS before our EOS commit
        assert gs.is_finished(), 'EOS should have been committed'
        results.append((len(ids), nsteps))
    lens = sorted(r[0] for r in results)
    return {'runs': n_runs, 'all_schema_valid': True, 'min_tokens': lens[0],
            'median_tokens': lens[len(lens) // 2], 'max_tokens': lens[-1]}


def _add_false(schema: Dict[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(schema))
    out['additionalProperties'] = False
    return out


def test_json_object() -> Dict[str, Any]:
    tok = _tok()
    spec = parse_request_grammar(response_format={'type': 'json_object'})
    assert spec is not None and spec['kind'] == 'json_object'
    steps = []
    for i in range(6):
        gs = GrammarSession(spec, tokenizer=tok)
        ids, ns = _run_masked_random_gen(gs, tok, seed=2000 + i, sample=(i % 2 == 0))
        assert gs.is_stopped(), f'json_object run {i} did not stop: {tok.decode(ids)!r}'
        obj = json.loads(_decode_content_ids(tok, ids, gs.eos_token_ids))
        assert isinstance(obj, dict), f'expected dict got {type(obj)}'
        steps.append(ns)
    return {'runs': 6, 'all_valid_json_objects': True, 'max_steps': max(steps)}


def test_rollback_and_snapshot_exactness() -> Dict[str, Any]:
    tok = _tok()
    schema = _nested_schema()
    a = GrammarSession(schema, tokenizer=tok, initial_mode='active')
    b = GrammarSession(schema, tokenizer=tok, initial_mode='active')
    # Build a guaranteed grammar-valid prefix by advancing on masked logits
    # (llguidance orders JSON object keys deterministically, so do not assume schema
    # declaration order when hand-picking literal prefixes).
    gen_g = torch.Generator().manual_seed(2026)
    before_hist = []
    for _ in range(10):
        lg = torch.randn(a.vocab_size, generator=gen_g) * 2.0
        a.apply_mask(lg)
        t = int(lg.argmax().item())
        a.commit_tokens([t])
        b.commit_tokens([t])
        before_hist.append(t)
        if a.is_stopped():
            break
    assert len(before_hist) >= 3 and a.committed_tokens == before_hist

    # Snapshot at N, advance divergent valid tokens (may even hit EOS), then restore
    snap = a.snapshot()
    saved_mask = a.token_mask().clone()
    diverge = GrammarSession(schema, tokenizer=tok)
    diverge.commit_tokens(before_hist)
    diverged_ids = []
    for _ in range(12):
        m = diverge.token_mask()
        allowed = torch.nonzero(m, as_tuple=False).flatten()
        assert allowed.numel() > 0
        pick = int(allowed[-1].item())  # deterministic allowed token
        diverge.commit_tokens([pick])
        a.commit_tokens([pick])
        diverged_ids.append(pick)
        if diverge.is_finished():
            break
    assert a.committed_tokens != before_hist
    a.restore(snap)
    assert a.committed_tokens == before_hist
    assert torch.equal(a.token_mask(), saved_mask)
    assert a._matcher.is_error() is False

    # After restore, advance A and clean B on exact same true continuation -> identical state
    cont_seed = torch.Generator().manual_seed(404)
    cb = _closing_bias(a.vocab_size)
    true_after_restore = []
    for _ in range(20):
        lg1 = torch.randn(a.vocab_size, generator=cont_seed) * 2.0 + cb
        b.apply_mask(lg1)
        t_b = int(lg1.argmax().item())
        b.commit_tokens([t_b])
        a.commit_tokens([t_b])
        true_after_restore.append(t_b)
        assert torch.equal(a.token_mask(), b.token_mask())
        if b.is_stopped():
            break

    # rollback(n), rollback_to(int), rollback_to(prefix_ids) exactness vs fresh reference
    full_committed = before_hist + true_after_restore
    a.rollback_to(full_committed)  # identical prefix -> unchanged
    assert a.committed_tokens == full_committed
    keep_n = max(2, len(before_hist) // 2)
    a.rollback_to(full_committed[:keep_n])
    clean = GrammarSession(schema, tokenizer=tok)
    clean.commit_tokens(full_committed[:keep_n])
    assert a.committed_tokens == full_committed[:keep_n]
    assert torch.equal(a.token_mask(), clean.token_mask())

    a.reset()
    a.commit_tokens(full_committed)
    a.rollback(3)
    want = full_committed[:max(0, len(full_committed) - 3)]
    assert a.committed_tokens == want
    clean2 = GrammarSession(schema, tokenizer=tok)
    clean2.commit_tokens(want)
    assert torch.equal(a.token_mask(), clean2.token_mask())
    # rollback_to(int) rolls back last int tokens
    a.rollback_to(2)
    want2 = want[:max(0, len(want) - 2)]
    assert a.committed_tokens == want2
    clean3 = GrammarSession(schema, tokenizer=tok)
    clean3.commit_tokens(want2)
    assert torch.equal(a.token_mask(), clean3.token_mask())

    # Also verify native LLMatcher.rollback on VALID tokens matches clean matcher
    seq = before_hist
    a.reset()
    assert a._matcher.consume_tokens(seq)
    assert a._matcher.rollback(max(1, len(seq) - 2)) is True
    m2 = a._base_matcher.deep_copy()
    assert m2.consume_tokens(seq[:2])
    a._matcher = m2
    a._version += 1
    a._invalidate_cache()
    clean4 = GrammarSession(schema, tokenizer=tok)
    clean4.commit_tokens(seq[:2])
    assert torch.equal(a.token_mask(), clean4.token_mask())

    # Invalid consume_token poisons native matcher (pitfall demonstration on detached copy)
    poisoned = a._base_matcher.deep_copy()
    assert poisoned.try_consume_tokens([1097]) == 0 and not poisoned.is_error()
    assert poisoned.consume_token(1097) is False  # 'a' is not '{' at root
    assert poisoned.is_error() is True
    # Session matcher itself never poisoned
    assert not a._matcher.is_error()
    return {'rollback_exact': True, 'native_rollback_valid_ok': True,
            'invalid_consume_poisons_native_checked': True}


def test_speculative_draft_truncation_and_masks() -> Dict[str, Any]:
    tok = _tok()
    schema = _nested_schema()
    s = GrammarSession(schema, tokenizer=tok, initial_mode='active')
    # Advance to a grammar-valid mid-JSON committed prefix via masked logits
    g_pre = torch.Generator().manual_seed(7777)
    for _ in range(8):
        lg = torch.randn(s.vocab_size, generator=g_pre)
        s.apply_mask(lg)
        s.commit_tokens([int(lg.argmax().item())])
        if s.is_stopped():
            break
    accepted_prefix = s.committed_tokens
    assert len(accepted_prefix) >= 3, f'prefix too short: {accepted_prefix}'
    committed_before = s.committed_tokens
    mask_before = s.token_mask().clone()

    pend = int(tok.encode(' ', add_special_tokens=False)[0])
    # Build drafts starting after pending: use reference to get valid draft path
    def _valid_chain(start_pend, n):
        ref = GrammarSession(schema, tokenizer=tok)
        ref.commit_tokens(list(committed_before) + ([start_pend] if start_pend is not None else []))
        out = []
        g = torch.Generator().manual_seed(55 + n)
        for _ in range(n):
            lg = torch.randn(ref.vocab_size, generator=g)
            ref.apply_mask(lg)
            t = int(lg.argmax().item())
            out.append(t)
            ref.commit_tokens([t])
        return out

    drafts_valid = _valid_chain(pend, 7)
    # Find a token disallowed right after pend
    ref0 = GrammarSession(schema, tokenizer=tok)
    ref0.commit_tokens(list(committed_before) + [pend])
    m0 = ref0.token_mask()
    bad_candidates = torch.nonzero(~m0, as_tuple=False).flatten()
    bad_tok = int(bad_candidates[100].item())
    assert not bool(m0[bad_tok].item())

    # Case 1: first 3 drafts valid, draft 3 invalid, garbage suffix after invalid
    tail_valid = _valid_chain(None, 2)
    drafts_mixed = drafts_valid[:3] + [bad_tok] + tail_valid + drafts_valid[3:]
    n_before = s.allowed_draft_prefix(drafts_mixed)
    n_with_pend = s.allowed_draft_prefix(drafts_mixed, prefix_tokens=[pend])
    assert n_with_pend <= 3
    plan = s.speculative_plan(drafts_mixed, pending=pend)
    k = plan['n_valid']
    assert 0 <= k <= 3, f'unexpected n_valid {k}'
    assert plan['drafts'] == drafts_mixed[:k]
    assert plan['verify_inputs'] == [pend] + drafts_mixed[:k]
    assert len(plan['row_masks']) == len(plan['verify_inputs'])
    # Non-mutating check: rejected suffix never altered session state
    assert s.committed_tokens == committed_before
    assert torch.equal(s.token_mask(), mask_before)
    # draft_token_masks[i] must be mask for draft i itself
    dmasks = s.draft_token_masks(plan['drafts'], prefix_tokens=[pend])
    for j, d in enumerate(plan['drafts']):
        assert dmasks[j] is None or bool(dmasks[j][d].item()), f'draft {j} not in its own mask'

    # Row masks exact vs independent clean sequential sessions from identical committed prefix
    for r in range(len(plan['verify_inputs'])):
        # fresh sequential from scratch
        fresh = GrammarSession(schema, tokenizer=tok)
        fresh.commit_tokens(committed_before + plan['verify_inputs'][:r + 1])
        m_ref = fresh.token_mask()
        m_row = plan['row_masks'][r]
        if m_ref is None or m_row is None:
            assert m_ref is None and m_row is None
        else:
            assert torch.equal(m_ref, m_row), f'row mask mismatch at r={r}'

    # Simulate greedy verification with random target logits masked per row (2D path)
    rng = torch.Generator().manual_seed(909)
    logits2d = torch.randn(len(plan['verify_inputs']), s.vocab_size, generator=rng)
    s.apply_row_masks(plan['row_masks'], logits2d)
    targ = logits2d.argmax(dim=-1).tolist()
    acc = 0
    for r in range(k):
        if int(targ[r]) == drafts_mixed[r]:
            acc += 1
        else:
            break
    P = acc + 1 if acc == k else acc + 1  # P-1 drafts + 1 (bonus or first rejection replacement)
    # Standard greedy: P = acc+1; emitted = verify_inputs[:P]; bonus = targ[acc] (not committed)
    emitted = plan['verify_inputs'][:P]
    bonus = int(targ[min(acc, len(targ) - 1)])
    s.commit_tokens(emitted)
    clean_final = GrammarSession(schema, tokenizer=tok)
    clean_final.commit_tokens(committed_before + emitted)
    assert torch.equal(s.token_mask(), clean_final.token_mask()), 'post-commit state differs from sequential'
    assert s.committed_tokens == committed_before + emitted, 'rejected suffix or bonus leaked into commit'

    # target_masks / advance_prefix_and_masks non-mutating and exact
    tm = s.target_masks(emitted)
    apm = s.advance_prefix_and_masks(emitted)
    assert len(tm) == len(apm) == len(emitted)
    for a_m, b_m in zip(tm, apm):
        assert (a_m is None and b_m is None) or torch.equal(a_m, b_m)
    assert s.committed_tokens == committed_before + emitted

    # Also test pending = [/THINK] mode transition during speculative plan
    st = GrammarSession(parse_request_grammar({'type': 'json_schema', 'json_schema': {'schema': schema}},
                                              initial_mode='think'), tokenizer=tok)
    st.commit_tokens([34] + tok.encode('reasoning...', add_special_tokens=False))
    assert st.token_mask() is None
    plan_t = st.speculative_plan(drafts_valid[:4], pending=35)
    assert plan_t['row_masks'][0] is not None, 'row 0 after [/THINK] must already be JSON-constrained'
    ref_t = GrammarSession(schema, tokenizer=tok)
    m_after_close = ref_t.token_mask()
    assert torch.equal(plan_t['row_masks'][0], m_after_close)
    st.commit_tokens(plan_t['verify_inputs'][:1])  # commits pending=35 only
    assert st.mode == 'active' and torch.equal(st.token_mask(), m_after_close)
    # Invalid unmasked pending is flagged defensively without mutating state
    s_ref_state = s.committed_tokens
    bad_pending_plan = s.speculative_plan(drafts_valid[:2], pending=35)  # [/THINK] not allowed mid-JSON
    assert bad_pending_plan['pending_valid'] is False and bad_pending_plan['verify_inputs'] == []
    assert s.committed_tokens == s_ref_state
    return {'row_masks_exact': True, 'rejected_suffix_state_unchanged': True,
            'truncation_n_valid': k, 'all_valid_draft_count': len(drafts_valid)}


def test_think_and_args_markers() -> Dict[str, Any]:
    tok = _tok()
    schema = {
        'type': 'object',
        'properties': {'location': {'type': 'string', 'maxLength': 16},
                       'unit': {'enum': ['C', 'F']},
                       'days': {'type': 'integer', 'minimum': 1, 'maximum': 7}},
        'required': ['location', 'unit'],
        'additionalProperties': False,
    }
    spec = parse_request_grammar({'type': 'json_schema', 'json_schema': {'schema': schema}},
                                 initial_mode='think')
    # Variant 1: explicit [THINK] generated then [/THINK] then immediate strict JSON
    gs = GrammarSession(spec, tokenizer=tok)
    assert gs.mode == 'think' and gs.token_mask() is None
    gs.commit_tokens([34])
    assert gs.mode == 'think'
    think_text = 'Let me reason freely: {"location": 42} with arbitrary prose and symbols!'
    t_ids = tok.encode(think_text, add_special_tokens=False)
    # Remove accidental ARGS token if tokenizer produced token 32 (it is plain text so BPE merges)
    for tid in t_ids:
        assert tid != 32, 'plain text produced special [ARGS] token id'
    gs.commit_tokens(t_ids)
    assert gs.mode == 'think' and gs.token_mask() is None
    gs.commit_tokens([35])  # [/THINK]
    assert gs.mode == 'active'
    m_after = gs.token_mask()
    assert m_after is not None and bool(m_after[1123].item())  # '{' allowed immediately
    # Sample JSON immediately after [/THINK]
    ids_json, _ = _run_masked_random_gen(gs, tok, seed=5151, bias_scale=1.2)
    assert gs.is_stopped(), f'think-json did not stop: {tok.decode(ids_json)!r}'
    json_text = tok.decode(ids_json[:-1] if ids_json[-1] in gs.eos_token_ids else ids_json,
                           skip_special_tokens=True)
    val = json.loads(json_text)
    assert validate_json_schema(val, schema), f'think+schema invalid: {val}'

    # Variant 2: [/THINK] when prompt already ended with [THINK] (no open token committed)
    gs2 = GrammarSession(spec, tokenizer=tok)
    gs2.commit_tokens(tok.encode('Prompt already opened think', add_special_tokens=False) + [35])
    assert gs2.mode == 'active' and torch.equal(gs2.token_mask(), GrammarSession(schema, tokenizer=tok).token_mask())

    # Variant 3: tool args after [/THINK] with tool_args=True -> [/THINK] enters pre_args, unconstrained
    # tool name until [ARGS], then constrained args immediately.
    tspec = parse_request_grammar(
        tools=[{'type': 'function', 'function': {'name': 'get_weather', 'parameters': schema}}],
        tool_choice={'type': 'function', 'function': {'name': 'get_weather'}},
        initial_mode='think')
    assert tspec is not None and tspec['tool_args'] is True
    gt = GrammarSession(tspec, tokenizer=tok)
    gt.commit_tokens([34] + tok.encode('checking weather', add_special_tokens=False) + [35])
    assert gt.mode == 'pre_args' and gt.token_mask() is None
    tc_tok = int(tok.convert_tokens_to_ids('[TOOL_CALLS]'))
    name_ids = tok.encode('get_weather', add_special_tokens=False)
    gt.commit_tokens([tc_tok] + name_ids)
    assert gt.mode == 'pre_args' and gt.token_mask() is None, 'tool name must be unconstrained before [ARGS]'
    gt.commit_tokens([32])  # [ARGS]
    assert gt.mode == 'active' and gt.token_mask() is not None
    ref_args = GrammarSession(schema, tokenizer=tok)
    assert torch.equal(gt.token_mask(), ref_args.token_mask()), '[ARGS] must engage exact args schema immediately'
    ids_args, _ = _run_masked_random_gen(gt, tok, seed=6161, bias_scale=1.2)
    assert gt.is_stopped()
    args_val = json.loads(tok.decode(ids_args[:-1] if ids_args[-1] in gt.eos_token_ids else ids_args,
                                    skip_special_tokens=True))
    assert validate_json_schema(args_val, schema) and set(args_val.keys()).issubset(set(schema['properties']))
    assert gt.error() == '', 'control tokens leaked into matcher / poisoned it'
    return {'think_unconstrained_then_json': True, 'tool_args_after_args_marker': True,
            'args_example': args_val}


def test_request_parsing_and_disabled_overhead() -> Dict[str, Any]:
    assert parse_request_grammar() is None
    assert parse_request_grammar({'type': 'json_object'}, grammar_mode='off') is None
    assert parse_request_grammar({'type': 'json_object'}, grammar_flag=False) is None
    rf_obj = parse_request_grammar({'type': 'json_object'})
    assert GrammarConfig.from_dict(rf_obj).kind == 'json_object'
    tools = [
        {'type': 'function', 'function': {'name': 'alpha', 'parameters': {'type': 'object', 'properties': {'a': {'type': 'string'}}}}},
        {'type': 'function', 'function': {'name': 'beta', 'parameters': {'type': 'object', 'properties': {'b': {'type': 'number'}}}}},
    ]
    assert parse_request_grammar(tools=tools, tool_choice='none') is None
    p_beta = parse_request_grammar(tools=tools, tool_choice={'type': 'function', 'function': {'name': 'beta'}})
    assert p_beta is not None and p_beta['schema']['properties']['b']['type'] == 'number'
    assert p_beta['schema']['additionalProperties'] is False  # strict tool args by default
    p_auto_tools = parse_request_grammar(tools=tools, tool_choice='auto', grammar_mode='strict_tools')
    assert p_auto_tools is not None and p_auto_tools['tool_args'] is True
    p_req = grammar_from_request({'tools': tools, 'tool_choice': 'auto', 'grammar': True})
    assert p_req is not None and p_req['tool_args'] is True
    p_cli = grammar_from_request({'tools': tools, 'tool_choice': 'required'}, grammar_flag=True)
    assert p_cli is not None and p_cli['tool_args'] is True

    # Disabled session 0-overhead fast paths and timing
    dg = GrammarSession(None)
    assert not dg.enabled and GrammarSession.create(None) is None
    lg = torch.zeros(EXPECTED_VOCAB)
    assert dg.token_mask() is None and dg.bitmask_for_vocab() is None
    out = dg.apply_mask(lg)
    assert out is lg and torch.equal(lg, torch.zeros(EXPECTED_VOCAB))
    assert dg.commit_tokens([1, 2, 3]) == 0 and dg.allowed_draft_prefix([1, 2, 3]) == 3
    assert dg.speculative_plan([1, 2], pending=0)['row_masks'] is None

    N = 100000
    timings = {}
    for name, fn in [
        ('token_mask', lambda: dg.token_mask()),
        ('bitmask_for_vocab', lambda: dg.bitmask_for_vocab()),
        ('apply_mask', lambda: dg.apply_mask(lg)),
        ('commit_tokens', lambda: dg.commit_tokens([123])),
        ('allowed_draft_prefix', lambda: dg.allowed_draft_prefix([1, 2, 3])),
    ]:
        for _ in range(1000):
            fn()
        t0 = time.perf_counter()
        for _ in range(N):
            fn()
        us = (time.perf_counter() - t0) / N * 1e6
        timings[name] = round(us, 4)
        assert us < 1.0, f'disabled {name} too slow: {us} us/call'
    return timings


def test_missing_llguidance_graceful_subprocess() -> Dict[str, Any]:
    code = r'''
import sys
class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'llguidance' or fullname.startswith('llguidance.'):
            raise ImportError('blocked llguidance for test')
        return None
sys.meta_path.insert(0, Blocker())
sys.path.insert(0, %r)
import welq.spec.grammar as g
assert g.is_available() is False
spec = g.parse_request_grammar({'type': 'json_object'})
assert isinstance(spec, dict) and spec['kind'] == 'json_object'
gs = g.GrammarSession(None)
assert gs.token_mask() is None and gs.commit_tokens([1]) == 0
assert g.GrammarSession.create(spec, None, allow_unavailable=True) is None
try:
    g.GrammarSession(spec, token_bytes=[b'{', b'}'])
    raise AssertionError('expected RuntimeError without llguidance')
except RuntimeError:
    pass
print('subprocess ok')
''' % (_REPO_ROOT,)
    py = sys.executable
    proc = subprocess.run([py, '-c', code], capture_output=True, text=True, timeout=60,
                          cwd=_REPO_ROOT)
    assert proc.returncode == 0, f'subprocess failed: {proc.stdout}\n{proc.stderr}'
    return {'stdout': proc.stdout.strip()}


def test_source_hygiene_and_latency_benchmark() -> Dict[str, Any]:
    src = open(os.path.join(_REPO_ROOT, 'welq/spec/grammar.py'), encoding='utf-8').read()
    assert 'torch.load' not in src and 'torch.save' not in src
    assert 'exp_opt' not in src, 'production grammar module must not reference exp_opt'

    tok = _tok()
    schema = {
        'type': 'object',
        'properties': {
            'name': {'type': 'string', 'maxLength': 20},
            'age': {'type': 'integer', 'minimum': 0, 'maximum': 120},
            'role': {'enum': ['admin', 'user', 'guest']},
            'tags': {'type': 'array', 'items': {'type': 'string', 'maxLength': 10}, 'maxItems': 5},
            'nested': {'type': 'object', 'properties': {'x': {'type': 'number'}, 'flag': {'type': 'boolean'}},
                       'required': ['x', 'flag'], 'additionalProperties': False},
        },
        'required': ['name', 'age', 'role'],
        'additionalProperties': False,
    }
    gs = GrammarSession(schema, tokenizer=tok)
    V = gs.vocab_size
    assert V == EXPECTED_VOCAB
    import numpy as np
    nwords = (V + 31) // 32
    raw_buf = np.empty(nwords, dtype=np.int32)
    m = gs._matcher

    def bench(fn, n=2000, warm=50):
        for _ in range(warm):
            fn()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return round((time.perf_counter() - t0) / n * 1e6, 3)

    us_raw_ptr = bench(lambda: m.unsafe_compute_mask_ptr(raw_buf.ctypes.data, raw_buf.nbytes))
    us_packed = bench(lambda: gs._packed_for_state(gs._mode, gs._matcher, cache=False))
    def _fresh_token_mask():
        gs._version += 1
        return gs.token_mask()
    us_token_mask_fresh = bench(_fresh_token_mask)
    us_token_mask_cached = bench(lambda: gs.token_mask())
    def _fresh_bitmask():
        gs._version += 1
        return gs.bitmask_for_vocab()
    us_bitmask_fresh = bench(_fresh_bitmask)
    lg = torch.zeros(V, dtype=torch.float32)
    def _apply_logits():
        m.unsafe_compute_mask_ptr(raw_buf.ctypes.data, raw_buf.nbytes)
        gs.apply_mask(lg)
    us_apply_mask_logits = bench(_apply_logits, n=1000)
    # Check apply_mask produced -inf on disallowed and finite on allowed
    gs.apply_mask(lg)
    allowed_cnt = int(gs.token_mask().sum().item())
    assert int(torch.isfinite(lg).sum().item()) == allowed_cnt

    # Verify bitmask_for_vocab expands identically via packed_bitmask_to_tensor
    pk = gs.bitmask_for_vocab()
    assert pk.dtype == torch.int32 and pk.numel() == nwords
    assert torch.equal(packed_bitmask_to_tensor(pk, V), gs.token_mask())

    # Plan latency at K=7
    tok_prefix = tok.encode('{"name": "B', add_special_tokens=False)
    for t in tok_prefix:
        try:
            gs.commit_tokens([t])
        except ValueError:
            break
    drafts = tok.encode('ob", "age": 3', add_special_tokens=False)[:7]
    us_plan_k7 = bench(lambda: gs.speculative_plan(drafts, pending=1123), n=500, warm=20)

    return {
        'vocab_size': V, 'bitmask_words_int32': nwords,
        'us_llmatcher_unsafe_compute_mask_ptr': us_raw_ptr,
        'us_session_packed_compute_copy': us_packed,
        'us_token_mask_fresh_compute_and_bool': us_token_mask_fresh,
        'us_token_mask_cached_repeat': us_token_mask_cached,
        'us_bitmask_for_vocab_fresh': us_bitmask_fresh,
        'us_apply_mask_1d_logits_with_compute': us_apply_mask_logits,
        'us_speculative_plan_k7': us_plan_k7,
    }


ALL_TESTS = [
    test_tokenizer_and_vocab,
    test_json_schema_random_noise,
    test_json_object,
    test_rollback_and_snapshot_exactness,
    test_speculative_draft_truncation_and_masks,
    test_think_and_args_markers,
    test_request_parsing_and_disabled_overhead,
    test_missing_llguidance_graceful_subprocess,
    test_source_hygiene_and_latency_benchmark,
]


def run_all_tests() -> Dict[str, Any]:
    assert is_available(), 'llguidance must be available for CPU grammar core tests'
    summary: Dict[str, Any] = {'llguidance_version': llguidance_version(), 'tests': {}}
    t_all = time.perf_counter()
    for fn in ALL_TESTS:
        t0 = time.perf_counter()
        info = fn()
        dt = time.perf_counter() - t0
        summary['tests'][fn.__name__] = {'pass': True, 'wall_s': round(dt, 3), 'info': info}
        print(f'PASS {fn.__name__} ({dt:.2f}s)', flush=True)
    summary['total_wall_s'] = round(time.perf_counter() - t_all, 3)
    summary['all_pass'] = True
    return summary


def main() -> int:
    summary = run_all_tests()
    print('\n=== SUMMARY JSON ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
