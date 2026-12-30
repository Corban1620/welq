"""exp161 checks: canonical Mistral-v15 serving formatter, output/SSE parser, serving gates."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt161'
CKPT = ROOT / 'exp_opt' / 'exp_opt159' / 'work' / 'ckpt' / 'welq_nemochonk_95b_2.50bpw'


@pytest.fixture(scope='module')
def tok():
    if not CKPT.exists():
        pytest.skip('exp159 tokenizer checkpoint missing')
    from welq.engine.nemochonk_cli import load_tok
    return load_tok(str(CKPT))


def test_exp161_shared_module_delegation():
    import welq.chat.nemochonk_v15 as m
    import welq.eval.nemochonk_chat as e
    assert m.render_nemochonk_text is e.render_nemochonk_text
    assert m.encode_nemochonk_conversation is e.encode_nemochonk_conversation
    assert m.FORMAT_VERSION == e.FORMAT_VERSION
    assert m.VALID_REASONING_EFFORTS == ('low', 'high', 'max')


def test_exp161_encode_chat_single_multiturn_and_effort(tok):
    from welq.chat.nemochonk_v15 import (encode_chat, render_nemochonk_text,
                                         DEFAULT_REASONING_EFFORT)
    assert DEFAULT_REASONING_EFFORT == 'high'
    text, _ = render_nemochonk_text(
        tok, [{'role': 'user', 'content': 'Hello'}], add_generation_prompt=True)
    assert '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]' in text
    assert '[INST]Hello[/INST]' in text
    assert '[THINK]' not in text
    for eff in ('low', 'high', 'max'):
        t, _ = render_nemochonk_text(tok, [{'role': 'user', 'content': 'Hi'}],
                                     reasoning_effort=eff)
        assert f'"reasoning_effort": "{eff}"' in t
    for bad in ('medium', 'none', '', 'HIGH2', 3):
        with pytest.raises(ValueError):
            encode_chat(tok, [{'role': 'user', 'content': 'Hi'}], reasoning_effort=bad)
    msgs = [
        {'role': 'user', 'content': 'one'},
        {'role': 'assistant', 'content': 'a1', 'reasoning_content': 'planA'},
        {'role': 'user', 'content': 'two'},
        {'role': 'assistant', 'content': 'a2', 'thinking': 'planB'},
        {'role': 'user', 'content': 'three'},
        {'role': 'assistant', 'content': 'a3'},
        {'role': 'user', 'content': 'four'},
    ]
    text, norm = render_nemochonk_text(tok, msgs, add_generation_prompt=True)
    assert '[THINK]planA[/THINK]a1' in text
    assert '[THINK]planB[/THINK]a2' in text
    assert '[THINK][/THINK]a3' in text
    assert text.count('[THINK]') == 3 and text.count('[/THINK]') == 3
    ids = encode_chat(tok, msgs, add_generation_prompt=True, reasoning_effort='max')
    assert len(ids) > 0
    assert '"reasoning_effort": "max"' in tok.decode(ids, skip_special_tokens=False)


def test_exp161_tools_tool_calls_and_results(tok):
    from welq.chat.nemochonk_v15 import render_nemochonk_text, normalize_conversation
    tools = [{'type': 'function', 'function': {
        'name': 'get_weather', 'description': 'weather',
        'parameters': {'type': 'object',
                       'properties': {'city': {'type': 'string'}},
                       'required': ['city']}}}]
    msgs = [
        {'role': 'user', 'content': 'Weather in Paris and London?'},
        {'role': 'assistant', 'content': 'Checking', 'reasoning_content': 'need tool',
         'tool_calls': [
             {'type': 'function', 'function': {'name': 'get_weather',
                                              'arguments': '{"city":"Paris"}'}},
             {'type': 'function', 'function': {'name': 'get_weather',
                                              'arguments': '{"city":"London"}'}},
         ]},
        {'role': 'tool', 'content': 'Paris sunny'},
        {'role': 'tool', 'content': 'London rainy'},
        {'role': 'user', 'content': 'Summarize.'},
    ]
    text, norm = render_nemochonk_text(tok, msgs, add_generation_prompt=True,
                                       extra_tools=tools)
    assert '[AVAILABLE_TOOLS]' in text and '[/AVAILABLE_TOOLS]' in text
    assert '"get_weather"' in text
    assert '[THINK]need tool[/THINK]Checking' in text
    assert ('[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}'
            '[TOOL_CALLS]get_weather[ARGS]{"city":"London"}') in text
    assert '[TOOL_RESULTS]Paris sunny[/TOOL_RESULTS]' in text
    assert '[TOOL_RESULTS]London rainy[/TOOL_RESULTS]' in text
    # Legacy functioncall/FUNCTION RESPONSE also canonicalizes into native blocks.
    legacy = [
        {'role': 'assistant', 'content': 'pre <functioncall> {"name": "get_weather", '
         '"arguments": {"city": "Paris"}}'},
        {'role': 'user', 'content': 'FUNCTION RESPONSE: sunny'},
    ]
    norm2 = normalize_conversation(legacy)
    assert norm2['messages'][0]['tool_calls'][0]['function']['name'] == 'get_weather'
    assert norm2['messages'][1]['role'] == 'tool'


def test_exp161_output_parser_nonstream():
    from welq.chat.nemochonk_v15 import parse_nemochonk_output
    r = parse_nemochonk_output('[THINK]plan [x][/THINK]Hello world')
    assert r['reasoning_content'] == 'plan [x]'
    assert r['content'] == 'Hello world'
    assert r['tool_calls'] == [] and r['finish_reason'] == 'stop'
    r = parse_nemochonk_output('plain no think')
    assert r['reasoning_content'] == '' and r['content'] == 'plain no think'
    r = parse_nemochonk_output('[THINK][/THINK]answer')
    assert r['reasoning_content'] == '' and r['content'] == 'answer'
    out = ('[THINK]call tools[/THINK]'
           '[TOOL_CALLS]get_weather[ARGS]{"city":"Paris","x":{"a":[1,2]}}'
           '[TOOL_CALLS]get_time[ARGS]{"tz":"UTC"} tail')
    r = parse_nemochonk_output(out)
    assert r['finish_reason'] == 'tool_calls'
    assert r['reasoning_content'] == 'call tools'
    assert r['content'] == ' tail'
    assert len(r['tool_calls']) == 2
    assert r['tool_calls'][0]['type'] == 'function'
    assert r['tool_calls'][0]['function']['name'] == 'get_weather'
    assert json.loads(r['tool_calls'][0]['function']['arguments']) == {'city': 'Paris', 'x': {'a': [1, 2]}}
    assert r['tool_calls'][1]['function']['name'] == 'get_time'
    assert r['tool_calls'][1]['id'] != r['tool_calls'][0]['id']
    r = parse_nemochonk_output('[TOOL_CALLS]only[ARGS]{}')
    assert r['finish_reason'] == 'tool_calls' and r['content'] == ''
    assert len(r['tool_calls']) == 1 and r['tool_calls'][0]['function']['arguments'] == '{}'


def test_exp161_output_parser_chunk_boundaries():
    from welq.chat.nemochonk_v15 import NemoChonkOutputParser, parse_nemochonk_output
    sample = ('[THINK]reason (THINK) inside, plan[/THINK]Hello [TOOL_CALLS]get_weather'
              '[ARGS]{"city":"Paris","meta":{"n":1}}'
              '[TOOL_CALLS]get_time[ARGS]{"tz":"UTC"} tail')
    want = parse_nemochonk_output(sample)
    for step in (1, 2, 3, 5, 7, 11):
        p = NemoChonkOutputParser()
        deltas = []
        for i in range(0, len(sample), step):
            deltas.extend(p.feed(sample[i:i + step]))
        deltas.extend(p.finish()[0])
        reasoning = ''.join(d.get('reasoning_content', '') for d in deltas)
        content = ''.join(d.get('content', '') for d in deltas)
        calls = []
        for d in deltas:
            for tc in d.get('tool_calls', []) or []:
                idx = int(tc['index'])
                while len(calls) <= idx:
                    calls.append({'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                calls[idx]['id'] = tc.get('id', calls[idx]['id'])
                calls[idx]['type'] = tc.get('type', 'function')
                calls[idx]['function']['name'] += tc.get('function', {}).get('name', '')
                calls[idx]['function']['arguments'] += tc.get('function', {}).get('arguments', '')
        assert reasoning == want['reasoning_content']
        assert content == want['content']
        assert p.finish_reason == 'tool_calls'
        assert len(calls) == 2
        for got, exp in zip(calls, want['tool_calls']):
            assert got['type'] == 'function' and got['id'] and got['function']['name'] == exp['function']['name']
            assert json.loads(got['function']['arguments']) == json.loads(exp['function']['arguments'])
        assert '[TOOL_CALLS]' not in content and '[/THINK]' not in reasoning and '[TOOL_CALLS]' not in reasoning
        assert '[ARGS]' not in ''.join(c['function']['arguments'] for c in calls)


def test_exp161_server_request_encoding_validation(tok):
    from welq.engine.nemochonk_server import NemoChonkServer
    srv = SimpleNamespace(tok=tok)
    ids = NemoChonkServer._encode_request(srv, {
        'messages': [{'role': 'user', 'content': 'hi'}],
        'tools': [{'type': 'function', 'function': {'name': 'f', 'parameters': {}}}],
        'reasoning_effort': 'low'})
    assert ids and '[AVAILABLE_TOOLS]' in tok.decode(ids, skip_special_tokens=False)
    with pytest.raises(ValueError):
        NemoChonkServer._encode_request(srv, {
            'messages': [{'role': 'user', 'content': 'hi'}], 'reasoning_effort': 'bad'})
    with pytest.raises(ValueError):
        NemoChonkServer._encode_request(srv, {'messages': 'not-a-list'})


def test_exp161_live_serving_results_when_present():
    p = EXP / 'results' / 'step2_live_serving161.jsonl'
    if not p.exists():
        pytest.skip('exp161 live serving run not available')
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    tests = {r['test']: r for r in rows if r.get('kind') == 'live_serving_test161'}
    assert {'multi_turn_chat', 'reasoning_content_separation',
            'tool_call_then_result_followup'} <= set(tests)
    for r in tests.values():
        assert r.get('pass_', r.get('pass')), r


def test_exp161_partb_parity_results_when_present():
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / 'exp_opt' / 'exp_opt161' / 'results' / 'step2_parity161.jsonl'
    if not p.exists():
        pytest.skip('exp161 parity run not available')
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    summaries = {r['tier']: r for r in rows if r.get('kind') == 'parity_summary161'}
    if not summaries:
        pytest.skip('exp161 parity results incomplete')
    for tier, s in summaries.items():
        assert s['pass_'] and s['graph_eager_maxdiff'] == 0.0
        mode_rows = [r for r in rows if r.get('kind') == 'parity_mode161' and r['tier'] == tier]
        for m in ('lookup', 'dflash'):
            mr = [r for r in mode_rows if r['mode'] == m]
            assert sum(r['matches'] for r in mr) == sum(r['total'] for r in mr) == 128


def test_exp161_resolve_auto_threshold_and_validation():
    from welq.engine.nemochonk_dflash_spec import resolve_spec_mode
    dummy = SimpleNamespace()
    factory = lambda: None
    assert resolve_spec_mode(dummy, 'auto', dflash_factory=factory, projected=0.999) == 'lookup'
    assert resolve_spec_mode(dummy, 'auto', dflash_factory=factory, projected=1.0) == 'dflash'
    assert resolve_spec_mode(dummy, 'lookup', dflash_factory=factory) == 'lookup'
    assert resolve_spec_mode(dummy, 'dflash', dflash_factory=factory) == 'dflash'
    assert resolve_spec_mode(dummy, 'off', dflash_factory=factory) == 'off'
    with pytest.raises(ValueError):
        resolve_spec_mode(dummy, 'bogus', dflash_factory=factory)
